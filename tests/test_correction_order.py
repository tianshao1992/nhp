"""Block dynamic constraint corrections on public, synthetic CPU systems."""

import os
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from nhp.fem import FEMatrices, craig_bampton, reduction
from research.cuda_fem.correction_order import chain, compare, dependent


class CorrectionOrderTests(unittest.TestCase):
    def test_legacy_modes_and_boundary_order(self):
        fe, b = chain(20)
        for enrich in [False, True]:
            v, hz, stats = craig_bampton(fe, b, 3, enrich=enrich)
            y, freq, report = craig_bampton(fe, b, 3, correction_order=int(enrich))
            np.testing.assert_allclose(y, v, atol=1e-12)
            np.testing.assert_allclose(freq, hz)
            np.testing.assert_array_equal(v[b], np.eye(len(b), v.shape[1]))
            self.assertEqual("correction_residual" in stats, enrich)
            self.assertNotIn("basis_bytes", stats)
            self.assertEqual(report["basis_bytes"], y.nbytes)

    def test_invalid_or_conflicting_order(self):
        fe, b = chain(20)
        for value in (True, False, np.bool_(True), -1, 1.0, "2"):
            with self.assertRaisesRegex(ValueError, "correction_order"):
                craig_bampton(fe, b, 3, correction_order=value)
        with self.assertRaisesRegex(ValueError, "correction_order"):
            craig_bampton(fe, b, 3, enrich=True, correction_order=0)

    def test_bound_checked_before_factorization(self):
        fe, b = chain(20)
        budget = 8 * 20 * (2 + 3 + 2 * 3)
        with patch.object(reduction, "_factor") as factor:
            for value in (0, -1, False, 1.5):
                with self.assertRaisesRegex(ValueError, "max_basis_bytes"):
                    craig_bampton(fe, b, 3, max_basis_bytes=value)
            with self.assertRaisesRegex(MemoryError, "basis"):
                craig_bampton(fe, b, 3, correction_order=3, max_basis_bytes=budget - 1)
            with self.assertRaises(MemoryError):
                craig_bampton(fe, b, 3, correction_order=np.int64(2**62), max_basis_bytes=budget)
            factor.assert_not_called()
        v, _, stats = craig_bampton(fe, b, 3, correction_order=3, max_basis_bytes=budget)
        self.assertEqual(stats["basis_bound_bytes"], budget)
        self.assertLessEqual(v.nbytes, budget)

    def test_zero_coupling_and_full_rank_saturation(self):
        fe = FEMatrices(M=np.eye(7), K=np.diag(np.arange(1.0, 8.0)))
        v, _, stats = craig_bampton(fe, [0, 1], 1, correction_order=5)
        self.assertEqual(v.shape, (7, 3))
        self.assertEqual(stats["correction_order_used"], 0)
        self.assertEqual(stats["correction_columns"], 0)
        fe, b = chain(9)
        v, _, stats = craig_bampton(fe, b, 2, correction_order=np.int64(2**62))
        self.assertEqual(v.shape, (9, 9))
        self.assertEqual(stats["basis_bound_bytes"], v.nbytes)
        self.assertEqual(stats["correction_columns"], 5)
        self.assertEqual(stats["correction_order_used"], 3)

    def test_dependent_ports_and_weak_independent_direction(self):
        for epsilon in (0.0, 1e-10):
            fe = dependent(epsilon, 1e-220)
            v, _, stats = craig_bampton(fe, [0, 1, 2], 1, correction_order=2)
            self.assertEqual(v.shape, (16, 8))
            self.assertEqual(stats["correction_columns"], 4)
            self.assertLess(stats["mass_orthogonality"], 1e-12)
            q = v[3:, 3:]
            np.testing.assert_allclose(q.T @ q, np.eye(5), atol=1e-12)
            self.assertAlmostEqual(np.linalg.norm(q[8:]) ** 2, 2, places=10)

    def test_span_contains_unprojected_taylor_coefficients(self):
        # Nonzero Mib makes the first correction different from Kii^-1 Mii Psi.
        fe, b = chain(24)
        fe = FEMatrices(M=fe.M + diags([0.05, 0.05], [-1, 1], shape=fe.M.shape), K=fe.K)
        v, _, report = craig_bampton(fe, b, 3, correction_order=3)
        np.testing.assert_array_equal(v[b], np.eye(2, v.shape[1]))
        i = np.arange(1, 23)
        m, k = (s.toarray()[np.ix_(i, i)] for s in (fe.M, fe.K))
        q = v[i, 2:]
        np.testing.assert_allclose(q.T @ m @ q, np.eye(q.shape[1]), atol=1e-11)
        rhs = (fe.M @ v[:, :2])[i]
        for _ in range(3):
            column = np.linalg.solve(k, rhs)
            projection = q @ (q.T @ m @ column)
            residual = np.linalg.norm(projection - column) / np.linalg.norm(column)
            self.assertLess(residual, 1e-10)
            rhs = m @ column
        self.assertLess(report["correction_residual"], 1e-8)

    def test_one_factor_and_fixed_device_width_after_rank_loss(self):
        panels = []
        lifecycle = []

        @contextmanager
        def host(k, width, cuda, threads):
            lifecycle.append("factor")
            self.assertTrue(cuda)
            self.assertEqual(width, 3)
            lu = splu(k.tocsc())

            def solve(rhs):
                if rhs.ndim == 2:
                    self.assertIn(rhs.shape[1], [1, width])
                    panels.append(rhs.copy())
                return lu.solve(rhs)

            try:
                yield solve
            finally:
                lifecycle.append("release")

        with patch.object(reduction, "_factor", host):
            v, _, _ = craig_bampton(dependent(), [0, 1, 2], 1, correction_order=3, cuda=True)
        self.assertEqual(lifecycle, ["factor", "release"])
        self.assertEqual(len(panels), 4)
        for panel in panels[-2:]:
            np.testing.assert_array_equal(panel[:, -1], 0.0)
            self.assertGreater(np.linalg.norm(panel[:, 1]), 0)
        self.assertEqual(v.shape, (16, 10))

    def test_missing_later_rhs_fails_equilibrium_check(self):
        fe, b = chain(24)
        with patch.object(reduction, "_moment_solve", lambda solve, rhs, width: np.zeros_like(rhs)):
            with self.assertRaisesRegex(ArithmeticError, "order 2"):
                craig_bampton(fe, b, 3, correction_order=2)

    def test_frequency_response_and_counterexample(self):
        result = {(r["order"], r["omega"]): r for r in compare((1, 3), (0.3, 0.65))}
        base, corrected = result[1, 0.3], result[3, 0.3]
        self.assertLess(corrected["balance"], base["balance"] / 20)
        self.assertLess(corrected["port"], 1e-7)
        self.assertLess(corrected["displacement"], 5e-4)
        # A tiny Galerkin residual is not evidence of full equilibrium near a pole.
        self.assertLess(result[3, 0.65]["projected"], 1e-10)
        self.assertGreater(result[3, 0.65]["balance"], 0.1)

    @unittest.skipUnless(os.environ.get("MKL_RT"), "optional oneMKL runtime")
    def test_pardiso_and_superlu_port_reconstruction(self):
        fe, b = chain(48)
        outputs = []
        for threads in (None, 1):
            v, _, _ = craig_bampton(fe, b, 3, correction_order=3, pardiso_threads=threads)
            z = fe.K - 0.09 * fe.M
            response = np.linalg.solve(v.T @ (z @ v), np.eye(v.shape[1], len(b)))
            outputs.append(v @ response)
        np.testing.assert_allclose(outputs[0], outputs[1], rtol=1e-8, atol=1e-11)
