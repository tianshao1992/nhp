"""High stiffness can hide a nonzero equilibrium error in ordinary CSR arithmetic."""

import unittest
from fractions import Fraction
from itertools import product
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from nhp.fem import PCG, SchurPCG, accurate_residual, block_pcg
from research.sparse_solvers.spring_balance import (
    _centered_distance2,
    force_solution,
    residual_floor,
    study,
)


class ResidualTests(unittest.TestCase):
    def test_centered_distance_matches_all_wraps(self):
        h = Fraction(3, 7)
        t = [Fraction(v, 31) for v in (-1, 0, 1, 17, 93, 93)]

        def centered(wrap):
            v = [x % h + j * h for x, j in zip(t, wrap)]
            mean = sum(v) / len(v)
            return sum((x - mean) ** 2 for x in v)

        expected = min(map(centered, product((0, 1), repeat=len(t))))
        self.assertEqual(_centered_distance2(t, h), expected)

    def test_floor_separates_mixed_and_uniform_loads(self):
        # Two nodes. The load imbalance cannot be supplied by one rounded spring.
        self.assertGreater(residual_floor(2**49, [63 / 64, 65 / 64], [0, 1 / 64]), 0.0156)
        rows = list(study([8, 9], maxiter=24))
        for row in rows:
            floor = row["residual_floor"]
            self.assertLessEqual(floor, row["compensated"])
            if row["case"] == "soft":
                self.assertEqual(floor, 0)
            else:
                self.assertEqual(floor > 1e-8, row["power"] == 9)

    def test_force_form_matches_small_direct_solution(self):
        d = sparse.diags([-1.0, 1.0], [0, 1], shape=(6, 7), format="csr")
        b = np.array([1.0, -1.0, 2.0, 1.0, 2.0, 3.0, 1.0])
        k = 13.0
        x, y, z = force_solution(d, k, b)
        ref = np.linalg.solve(np.eye(7) + k * (d.T @ d).toarray(), b)
        assert_allclose(x, ref, rtol=1e-13)
        assert_allclose(y, k * (d @ ref), atol=1e-13)
        assert_allclose(d @ z, y, atol=1e-13)

    def test_force_balance_does_not_certify_rounded_displacements(self):
        rows = list(study([14], maxiter=24))
        self.assertEqual(len(rows), 12)
        mixed = {r["method"]: r for r in rows if r["case"] == "mixed"}
        self.assertTrue(mixed["forces"]["split_passed"])
        self.assertLess(mixed["forces"]["displacement"], 1e-12)
        for row in mixed.values():
            self.assertFalse(row["passed"])
            self.assertGreater(row["element"], 1e-8)
            self.assertGreater(row["compensated"], 1e-8)

    def test_rounded_product_cannot_certify_a_warm_start(self):
        k = 2.0**40
        a = sparse.csr_matrix([[1 + k, -k], [-k, 1 + k]])
        b = np.ones(2)
        x = b + 2.0**-20
        assert_array_equal(accurate_residual(a, x, b), b - x)
        result = PCG(a).solve(b, x0=x)
        self.assertTrue(result.converged)
        self.assertGreater(result.steps, 0)
        assert_allclose(result.x, b, atol=1e-9, rtol=0)

    def test_split_products_match_exact_rational_residual(self):
        rng = np.random.default_rng(13)
        a = sparse.csr_matrix(rng.normal(size=(17, 21)) * 1e13)
        x = rng.normal(size=(21, 4))[:, ::2]
        b = a @ x
        b[2] = 0
        ref = np.empty_like(b)
        for i, row in enumerate(a.toarray()):
            for j, u in enumerate(x.T):
                dot = sum(Fraction(float(c)) * Fraction(float(v)) for c, v in zip(row, u))
                ref[i, j] = float(Fraction(float(b[i, j])) - dot)
        assert_allclose(accurate_residual(a, x, b), ref, rtol=2e-15, atol=0)

    def test_wide_and_empty_rows_cross_batch_boundaries(self):
        a = sparse.csr_matrix(np.ones((1, 65537)))
        a = sparse.vstack([a, a * 0, a], format="csr")
        a.eliminate_zeros()
        x = np.ones(a.shape[1])
        b = np.arange(3.0)
        assert_array_equal(accurate_residual(a, x, b), b - a @ x)
        for bad in (x[:-1], x * 1j, x * np.nan, x[:, None]):
            with self.assertRaises(ValueError):
                accurate_residual(a, bad, b)
        with self.assertRaises(ValueError):
            accurate_residual(a.tocsc(), x, b)
        with self.assertRaises(ValueError):
            accurate_residual(a, x, 1.0)

    def test_ordinary_problems_stay_on_the_sparse_path(self):
        a = sparse.eye(24, format="csr")
        with patch("nhp.fem.residual.accurate_residual", side_effect=AssertionError):
            self.assertTrue(PCG(a).solve(np.ones(24)).converged)
            self.assertTrue(block_pcg(PCG(a), np.eye(24, 3)).converged)

    def test_many_stiff_springs_and_element_force_balance(self):
        n, k = 129, 1e11
        d = sparse.diags([-1.0, 1.0], [0, 1], shape=(n - 1, n))
        a = (sparse.eye(n) + k * (d.T @ d)).tocsr()
        labels = np.minimum(np.arange(n) // 16, 7)
        labels[16:-1:16] = -1
        b = np.ones(n)
        outputs = [
            PCG(a).solve(b),
            block_pcg(PCG(a), np.column_stack([b, b * 0])),
            SchurPCG(a, labels).solve(b),
            SchurPCG(a, labels).solve(np.column_stack([b, 2 * b, b * 0]), batch_size=3),
            SchurPCG(a, labels, cache_bytes=4096).solve(b),
        ]
        for out in outputs:
            x = out.x if out.x.ndim == 1 else out.x[:, 0]
            r = b - (x + d.T @ (k * (d @ x)))
            self.assertTrue(out.converged)
            self.assertLessEqual(np.linalg.norm(r) / np.linalg.norm(b), 1e-8)
            assert_allclose(x, b, rtol=1e-8, atol=0)
