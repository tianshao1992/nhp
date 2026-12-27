"""Right-preconditioned Arnoldi on a fixed shifted pencil."""

import unittest
from fractions import Fraction
from math import fsum
from unittest.mock import Mock, patch

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.fem import ShiftedKrylov
from nhp.fem.residual import _grid_sum, _pencil_residual


class ShiftedTests(unittest.TestCase):
    def test_decision_uses_original_pencil_near_resonance(self):
        # Kx - σMx can round to 1 even with an inaccurate displacement. Forming
        # K - σM first also loses information when σM is not exactly represented.
        for k, m, shift in (
            (3.0, 1.0, 3.0 - 2.0**-40),
            (1.0, 3.0, 0.3333333333),
            (4.0, 1.0, 4.0 - 2.0**-40),
        ):
            a = sparse.csr_matrix([[k]])
            basis = ShiftedKrylov(a, sparse.eye(1) * m, [1.0], 0, lambda r: r / k)
            actual = Fraction(k) - Fraction(m) * Fraction(shift)
            for width in (1, 3, 8):
                results = list(basis.solve_many([shift, 0, shift], block=width))
                self.assertTrue(results[1].converged)
                for field in (results[0], results[2], basis.solve(shift)):
                    expected = float(abs(1 - actual * Fraction(float(field.x[0].real))))
                    self.assertEqual(field.converged, expected <= 1e-8)
                    self.assertAlmostEqual(field.residual, expected, delta=1e-15)
                    if k == 4:  # exactly representable 2^40, despite cancellation
                        self.assertTrue(field.converged)
                        self.assertEqual(field.x[0], 2.0**40)

    def test_stiff_internal_spring_cancels_in_translation(self):
        c = 2.0**40
        k = sparse.csr_matrix([[1 + c, -c], [-c, 1 + c]])

        def inverse(v):
            mean = (v[0] + v[1]) / 2
            return mean + (v - mean) / (1 + 2 * c)

        basis = ShiftedKrylov(k, sparse.eye(2), np.ones(2), 0, inverse)
        for field in (basis.solve(0.25), *basis.solve_many([0.25, 0.25])):
            self.assertTrue(field.converged)
            self.assertLess(field.residual, 1e-14)
            assert_allclose(field.x, 4 / 3, rtol=1e-14)

    def test_large_stationary_support_does_not_force_full_replay(self):
        # The stiff degree of freedom is unloaded. Its displacement vanishes,
        # so it cannot contaminate the balance on the second degree of freedom.
        k = sparse.diags([2.0**44, 3.0], format="csr")
        m = sparse.eye(2)
        b = np.array([0.0, 1.0])
        solver = ShiftedKrylov(k, m, b, 0, lambda v: v / k.diagonal())
        with patch("nhp.fem.shifted._pencil_residual", wraps=_pencil_residual) as replay:
            first, second = solver.solve_many([0.25, 0.5j])
            third = solver.solve(0.25)
            self.assertTrue(first.converged and second.converged and third.converged)
            assert_allclose(first.x, b / 2.75)
            assert_allclose(second.x, b / (3 - 0.5j))
            replay.assert_not_called()
            # The same pencil near resonance must still go through compensation.
            near = solver.solve(3.0 - 2.0**-40)
            self.assertTrue(near.converged)
            self.assertGreater(replay.call_count, 0)

    def test_uncanonicalized_stiffness_keeps_cancelling_products(self):
        # Summing the duplicates before taking their magnitudes would hide
        # large internal forces and change the caller's sparse input.
        c = 2.0**52
        k = sparse.csr_matrix(([c, 0.25, -c], [0, 0, 0], [0, 3]), shape=(1, 1))
        solver = ShiftedKrylov(k, sparse.eye(1), [1], 0, lambda r: r * 4)
        result = solver.solve(0)
        self.assertEqual(k.nnz, 3)
        self.assertTrue(result.converged)
        self.assertEqual(result.residual, 0)
        assert_allclose(result.x, [4])

    def test_compensated_complex_rows_cross_a_batch_boundary(self):
        n = 8200
        k = sparse.eye(n, format="csr") * (3 + 2j)
        m = sparse.eye(n, format="csr") * (1 + 0.5j)
        x = np.full(n, 1.25 - 0.75j)
        b = np.arange(n) + 0.5j
        shift = 1.25 - 0.125j
        ref = b - ((3 + 2j) - (1 + 0.5j) * shift) * x
        np.testing.assert_array_equal(_pencil_residual(k, m, shift, x, b), ref)
        # A missing mass row must not truncate the corresponding stiffness row.
        empty = sparse.csr_matrix((n, n))
        np.testing.assert_array_equal(_pencil_residual(k, empty, shift, x, b), b - (3 + 2j) * x)

    def test_grid_shortcut_preserves_tails_at_and_around_half_a_grid_unit(self):
        # Three terms per nonempty row, largest 1. The extraction offset
        # is 1.5 * 2**3, so one half of a grid unit is 2**-50.
        half = 2.0**-50
        kptr = np.array([0, 1, 1, 2, 2])
        mptr = np.array([0, 1, 1, 2, 2])
        b = np.array([1.0, 0.0, -1.0, 0.0])
        for t in (0.0, np.nextafter(half, 0), half, np.nextafter(half, 1)):
            k, m = (np.array([-1.0, 1.0]),), (np.array([t, -t]),)
            result, _ = _grid_sum(b, kptr, k, mptr, m)
            np.testing.assert_array_equal(result, [t, 0, -t, 0])

    def test_shared_splits_preserve_all_parts_of_complex_triple_products(self):
        def pair(z):
            return Fraction(z.real), Fraction(z.imag)

        def multiply(a, b):
            u, v = a
            x, y = b
            return u * x - v * y, u * y + v * x

        # Both signs in the imaginary matrix products matter after cancellation.
        x = np.array([1.3 - 0.7j])
        s = 1.1 + 1.9j
        k = sparse.csr_matrix([[2.11 + 1.3j]])
        m = sparse.csr_matrix([[0.9 - 1.1j]])
        for scale in (1.0, -2.0):
            m.data *= scale
            b = k @ x - s * (m @ x)
            r = _pencil_residual(k, m, s, x, b)
            force = pair(b[0])
            stiffness = multiply(pair(k.data[0]), pair(x[0]))
            inertia = multiply(pair(m.data[0]), multiply(pair(s), pair(x[0])))
            exact = [float(f - a + c) for f, a, c in zip(force, stiffness, inertia, strict=True)]
            np.testing.assert_array_equal(r, [complex(*exact)])

    def test_batched_product_sums_and_borderline_fallback(self):
        # Alternate empty rows for *both* matrices, including trailing zeros.
        rng = np.random.default_rng(20261228)
        n = 2304
        rows = np.arange(n - 1)
        i = np.repeat(rows[rows % 3 != 0], 48)
        j = rng.integers(n, size=len(i))
        k = sparse.csr_matrix((rng.normal(size=len(i)), (i, j)), shape=(n, n))
        m = sparse.diags((np.arange(n) % 2) * (0.25 + 0.125j), format="csr")
        x = rng.normal(size=n) + 0.25j
        shift = 4 - 2j
        b = (k @ x - shift * (m @ x)) + 1e-7j
        ref = _pencil_residual(k, m, shift, x, b)
        tol = np.linalg.norm(ref)
        with patch("nhp.fem.residual.fsum", side_effect=AssertionError):
            checked = _pencil_residual(k, m, shift, x, b, target=2 * tol)
            assert_allclose(checked, ref, atol=1e-18, rtol=1e-12)
        with patch("nhp.fem.residual.fsum", wraps=fsum) as exact:
            borderline = _pencil_residual(k, m, shift, x, b, target=tol)
            self.assertGreater(exact.call_count, 0)
            np.testing.assert_array_equal(borderline, ref)

    def test_segmented_cancellation_does_not_skip_refinement(self):
        n = 1024
        solver = ShiftedKrylov(sparse.eye(n) * 3, sparse.eye(n), np.ones(n), 0, lambda v: v / 3)
        shift = 3.0 - 2.0**-40
        out = solver.solve(shift)
        self.assertTrue(out.converged)
        self.assertEqual(out.refinements, 2)
        np.testing.assert_array_equal(out.x, np.full(n, out.x[0]))
        self.assertAlmostEqual(out.residual, abs(1 - (3 - shift) * out.x[0]), delta=1e-15)

    def test_replay_is_limited_to_questionable_columns(self):
        basis = ShiftedKrylov(
            sparse.eye(1) * 3, sparse.eye(1), [1.0], 0, lambda r: r / 3, refine_steps=0
        )
        shift = 3.0 - (1 + 1j) * 2.0**-40
        with patch("nhp.fem.shifted._pencil_residual", wraps=_pencil_residual) as replay:
            first, near, last = basis.solve_many([0, shift, 0.1j])
        self.assertTrue(first.converged and last.converged)
        self.assertEqual(replay.call_count, 1)
        self.assertEqual(replay.call_args.args[2], shift)
        expected = abs(1 - (3 - shift) * near.x[0])
        self.assertAlmostEqual(near.residual, expected, delta=1e-15)
        self.assertEqual(near.converged, expected <= 1e-8)

    def test_projected_correction_recovers_resonance_without_new_anchor_solve(self):
        k, m = sparse.eye(1) * 3, sparse.eye(1)
        shift = 3.0 - 2.0**-40
        previous = np.inf
        for budget in (0, 1, 2):
            inverse = Mock(side_effect=lambda r: r / 3)
            basis = ShiftedKrylov(k, m, [1.0], 0, inverse, refine_steps=budget)
            result = basis.solve(shift)
            first, far, last = basis.solve_many([shift, 0.0, shift])
            self.assertTrue(far.converged)
            self.assertEqual(far.refinements, 0)
            self.assertFalse(np.shares_memory(first.x, last.x))
            for point in (result, first, last):
                actual = abs(1 - (3 - shift) * point.x[0])
                self.assertLess(actual, previous)
                self.assertAlmostEqual(point.residual, actual, delta=1e-15)
                self.assertEqual(point.converged, actual <= 1e-8)
                self.assertEqual(point.dimension, 1)
                self.assertEqual(point.refinements, budget)
            previous = result.residual
            self.assertEqual(inverse.call_count, 1)
        self.assertTrue(result.converged)

    def test_singular_shift_does_not_gain_a_spurious_correction(self):
        basis = ShiftedKrylov(sparse.eye(1) * 4, sparse.eye(1), [1.0], 0, lambda r: r / 4)
        failed = basis.solve(4)
        self.assertFalse(failed.converged)
        self.assertEqual(failed.refinements, 0)
        self.assertEqual(failed.residual, 1.0)

        # A bad anchor on a stiff pair reverses the translation. The suggested
        # correction increases the defect and must leave the first iterate intact.
        c = 2.0**50
        stiffness = sparse.csr_matrix([[1 + c, -c], [-c, 1 + c]])
        wrong = ShiftedKrylov(stiffness, sparse.eye(2), [1, 1], 0, np.negative)
        rejected = wrong.solve(0.0)
        self.assertFalse(rejected.converged)
        self.assertEqual(rejected.refinements, 0)
        self.assertAlmostEqual(rejected.residual, 2.0)
        assert_allclose(rejected.x, -np.ones(2))

        for steps in (-1, 0.5, True):
            with self.assertRaisesRegex(ValueError, "refinement"):
                ShiftedKrylov(sparse.eye(1), sparse.eye(1), [1.0], 0, np.copy, refine_steps=steps)

    def test_one_anchor_for_complex_shifts_noncommuting_and_singular_mass(self):
        k = sparse.diags([0.3, 4.0, -1.0], [-1, 0, 1], shape=(12, 12), format="csr")
        m = sparse.diags(np.arange(12.0), format="csr")
        b = np.arange(12.0) + 1j
        anchor = 0.17 - 0.04j
        inverse = Mock(wraps=splu((k - anchor * m).tocsc()).solve)
        basis = ShiftedKrylov(k, m, b, anchor, inverse)
        for shift in (anchor, anchor + 0.001j, 0.8 - 0.03j, 0.1, anchor):
            result = basis.solve(shift, rtol=1e-11)
            self.assertTrue(result.converged)
            self.assertEqual(inverse.call_count, result.dimension)
            ref = np.linalg.solve((k - shift * m).toarray(), b)
            assert_allclose(result.x, ref, rtol=1e-9, atol=1e-10)
        count = inverse.call_count
        basis.solve(anchor)
        self.assertEqual(inverse.call_count, count)

    def test_invariant_subspace_and_zero_mass(self):
        for m in (sparse.eye(5), sparse.csr_matrix((5, 5))):
            basis = ShiftedKrylov(sparse.eye(5), m, np.ones(5), 0, np.copy)
            result = basis.solve(1j)
            self.assertEqual(result.dimension, 1)
            self.assertTrue(result.converged)
            assert_allclose(result.x, 1 / (1 - 1j * m.diagonal()))

    def test_limit_and_wrong_anchor_never_claim_success(self):
        k = sparse.eye(4)
        m = sparse.diags(np.arange(4.0))
        b = np.ones(4)
        basis = ShiftedKrylov(k, m, b, 0, np.copy, max_basis=1)
        self.assertFalse(basis.solve(0.2).converged)
        self.assertTrue(basis.solve(0).converged)
        wrong = ShiftedKrylov(k, m, b, 0, lambda r: r * 0.5)
        result = wrong.solve(0)
        self.assertFalse(result.converged)
        self.assertAlmostEqual(result.residual, 0.5)

    def test_blocked_shifts_reuse_one_basis_and_check_each_column(self):
        k = sparse.diags([0.3, 4.0, -1.0], [-1, 0, 1], shape=(12, 12), format="csr")
        m = sparse.diags(np.arange(12.0), format="csr")
        b = np.arange(12.0) + 1j
        anchor = 0.17 - 0.04j
        shifts = (anchor, 0.8 - 0.03j, 0.1, anchor + 0.001j, anchor)
        for block in (1, 3, 8):
            inverse = Mock(wraps=splu((k - anchor * m).tocsc()).solve)
            basis = ShiftedKrylov(k, m, b, anchor, inverse)
            fields = list(basis.solve_many(shifts, block=block, rtol=1e-11))
            self.assertEqual(len(fields), len(shifts))
            self.assertEqual(inverse.call_count, basis.dimension)
            for shift, field in zip(shifts, fields, strict=True):
                z = k - shift * m
                self.assertTrue(field.converged)
                self.assertLessEqual(np.linalg.norm(z @ field.x - b) / np.linalg.norm(b), 1e-11)
                assert_allclose(field.x, np.linalg.solve(z.toarray(), b), rtol=1e-9, atol=1e-10)
            self.assertFalse(np.shares_memory(fields[0].x, fields[-1].x))

    def test_enrichment_resolves_a_weak_detector_without_an_extra_anchor_solve(self):
        k = sparse.eye(2)
        m = sparse.diags([0.125, 1.0])
        b = np.array([1.0, 1e-9])
        near = 1 / (1 + 0.0113j)
        far = 8 - 0.5j
        shifts = [near, far, near]
        exact = b / (1 - near * m.diagonal())
        for real in (True, False):
            for enrich, block in ((False, 3), (True, 1), (True, 3)):
                inverse = Mock(wraps=np.copy)
                solver = ShiftedKrylov(k, m, b, 0, inverse, real_basis=real)
                first, second, last = solver.solve_many(shifts, block=block, enrich=enrich)
                self.assertEqual(inverse.call_count, 2)
                self.assertTrue(first.converged and second.converged and last.converged)
                self.assertFalse(np.shares_memory(first.x, last.x))
                assert_allclose(last.x, exact, rtol=1e-10)
                if enrich and block == 3:
                    self.assertEqual(first.dimension, 2)
                    assert_allclose(first.x, exact, rtol=1e-10)
                else:
                    self.assertEqual(first.dimension, 1)
                    self.assertGreater(abs(first.x[1] / exact[1] - 1), 0.99)
        with self.assertRaisesRegex(ValueError, "enrich"):
            list(solver.solve_many(shifts, enrich=1))

    def test_enrichment_keeps_a_valid_prefix_if_the_full_space_fails(self):
        # Only the second application of the inverse is inaccurate. A small
        # projected residual in two dimensions then hides a large true defect.
        calls = []

        def inverse(q):
            calls.append(1)
            return q if len(calls) == 1 else q * 1.01

        k, m = sparse.eye(2), sparse.diags([0.125, 1.0])
        b = np.array([1.0, 1e-9])
        solver = ShiftedKrylov(k, m, b, 0, inverse, real_basis=True)
        near = 1 / 1.01 - 1e-9
        first, second = solver.solve_many([near, 8 - 0.5j], enrich=True)
        self.assertTrue(first.converged and second.converged)
        self.assertEqual(first.dimension, 1)
        self.assertLess(np.linalg.norm((k - near * m) @ first.x - b), 1e-8)
        self.assertFalse(solver.solve(near).converged)
        self.assertEqual(len(calls), 2)

    def test_blocked_shift_limits_and_rejected_prediction(self):
        a = sparse.eye(5)
        mass = sparse.diags(np.arange(5.0))
        b = np.ones(5)
        basis = ShiftedKrylov(a, mass, b, 0, np.copy, max_basis=1)
        first, second = basis.solve_many([0.0, 0.2])
        self.assertTrue(first.converged)
        self.assertFalse(second.converged)
        # The projected problem at the anchor has zero defect even for a bad inverse.
        wrong = ShiftedKrylov(a, mass, b, 0, lambda r: r * 0.5)
        [failed] = wrong.solve_many([0])
        self.assertFalse(failed.converged)
        self.assertAlmostEqual(failed.residual, 0.5)
        self.assertEqual(failed.dimension, len(b))
        for shifts, width in (([1, np.nan], 1), ([[1]], 1), ([1], 0), ([1], True)):
            with self.assertRaises(ValueError):
                list(basis.solve_many(shifts, block=width))

    def test_real_anchor_keeps_complex_fields_with_half_basis_storage(self):
        n = 12
        k = sparse.diags([-0.2, 4.0, -0.2], [-1, 0, 1], shape=(n, n), format="csr")
        m = sparse.diags(np.arange(n, dtype=float), format="csr")
        b = np.arange(n, dtype=float) + 1
        anchor = -0.1
        inverse = Mock(wraps=splu((k - anchor * m).tocsc()).solve)
        basis = ShiftedKrylov(k, m, b, anchor, inverse, real_basis=True)
        shifts = [0.1j, 0.4 - 0.02j, 0.4 + 0.02j, anchor]
        result = list(basis.solve_many(shifts, block=3, rtol=1e-11))
        self.assertEqual(basis.u.nbytes + basis.v.nbytes, 8 * n * (2 * n + 1))
        for shift, field in zip(shifts, result, strict=True):
            ref = np.linalg.solve((k - shift * m).toarray(), b)
            self.assertTrue(field.converged)
            assert_allclose(field.x, ref, rtol=1e-9, atol=1e-11)
            assert_allclose(basis.solve(shift, rtol=1e-11).x, ref, rtol=1e-9, atol=1e-11)
        assert_allclose(result[1].x, result[2].x.conj())
        self.assertEqual(inverse.call_count, basis.dimension)
        for call in inverse.call_args_list:
            self.assertEqual(call.args[0].dtype, np.float64)

    def test_real_anchor_resonance_and_invalid_inputs(self):
        k, m = 3 * sparse.eye(1), sparse.eye(1)
        basis = ShiftedKrylov(k, m, [1.0], 0, lambda v: v / 3, real_basis=True)
        shift = 3.0 - (1 + 1j) * 2.0**-40
        out = basis.solve(shift)
        self.assertTrue(out.converged)
        self.assertGreater(out.refinements, 0)
        self.assertLessEqual(abs(1 - (3 - shift) * out.x[0]), 1e-8)
        for args in (
            (k, m, [1.0], 1j),
            (k, m, [1 + 1j], 0),
            (k * (1 + 1j), m, [1.0], 0),
            (k, m * 1j, [1.0], 0),
        ):
            with self.assertRaisesRegex(ValueError, "real"):
                ShiftedKrylov(*args, np.copy, real_basis=True)
        with self.assertRaisesRegex(ValueError, "real_basis"):
            ShiftedKrylov(k, m, [1.0], 0, np.copy, real_basis="auto")
        bad = ShiftedKrylov(k, m, [1.0], 0, lambda r: r * 1j, real_basis=True)
        with self.assertRaisesRegex(ArithmeticError, "real"):
            bad.solve(0.0)
        self.assertEqual(bad.dimension, 0)

    def test_bad_inputs(self):
        a = sparse.eye(2)
        for b in ([0, 0], [0], [np.nan, 0], [[1], [1]]):
            with self.assertRaises(ValueError):
                ShiftedKrylov(a, a, b, 0, np.copy)
        for width in (0, True, 1.5):
            with self.assertRaises(ValueError):
                ShiftedKrylov(a, a, [1, 1], 0, np.copy, max_basis=width)
        basis = ShiftedKrylov(a, a, [1, 1], 0, lambda r: np.nan * r)
        with self.assertRaises(ValueError):
            basis.solve(np.inf)
        with self.assertRaisesRegex(ArithmeticError, "anchor"):
            basis.solve(0.2)
