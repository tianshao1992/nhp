"""柔度二次余项 / Independently check the work of missed modes."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix, eye

from nhp.fem import PCG, compliance_bounds


class ComplianceTests(unittest.TestCase):
    def test_resolved_and_invisible_probes_with_opposite_cross_terms(self):
        d, e = 2**-40, 2**-24
        a = csr_matrix([[1, 1 - d], [1 - d, 1]])
        f = np.array([[1 + e, 1 - e], [1 - e, 1 + e]])
        solver = PCG(a)
        solutions = [solver.solve(b, rtol=1e-6) for b in f.T]
        self.assertTrue(all(out.converged and out.steps == 1 for out in solutions))
        x = np.column_stack([out.x for out in solutions])
        truth = 2 / (2 - d) + (2 * e**2 / d) * np.array([[1, -1], [-1, 1]])
        blind = compliance_bounds(a, f, x, directions=[1, 1], eigenvalue_floor=d)
        assert_allclose(blind.stationary, f.T @ x, atol=2e-14)
        self.assertLess(abs(blind.gain).max(), 1e-20)
        self.assertGreater(truth[0, 0] - blind.lower[0, 0], 0.007)
        self.assertLess(truth[0, 1] - blind.lower[0, 1], -0.007)
        assert_allclose(blind.upper, truth, rtol=1e-12)
        seen = compliance_bounds(a, f, x, directions=[1, -1], eigenvalue_floor=d)
        assert_allclose(seen.lower, truth, rtol=1e-13)
        assert_allclose(seen.upper, truth, rtol=1e-13)
        self.assertEqual(seen.rank, 1)

    def test_partial_projection_and_psd_order(self):
        rng = np.random.default_rng(571)
        k, z = rng.normal(size=(9, 9)), rng.normal(size=(9, 4))
        a = csr_matrix(k.T @ k + 0.5 * np.eye(9))
        f, x = rng.normal(size=(2, 9, 3))
        truth = f.T @ np.linalg.solve(a.toarray(), f)
        r = f - a @ x
        check = compliance_bounds(a, f, x, directions=z, eigenvalue_floor=0.5)
        y = z @ np.linalg.solve(z.T @ (a @ z), z.T @ r)
        s = r - a @ y
        assert_allclose(check.gain, r.T @ y, rtol=1e-12)
        assert_allclose(truth - check.lower, s.T @ np.linalg.solve(a.toarray(), s))
        for h in (check.gain, truth - check.lower, check.upper - truth):
            self.assertGreater(np.linalg.eigvalsh(h)[0], -1e-11)

    def test_rank_and_scale_are_independent_of_column_units(self):
        a = csr_matrix([[3, -1], [-1, 2]])
        f = np.diag([1e-12, 1e12])
        z = np.array([[1e-200, 0, 3, 0], [0, 1e200, 0, 0]])
        check = compliance_bounds(a, f, np.zeros_like(f), directions=z)
        self.assertEqual(check.rank, 2)
        self.assertIsNone(check.upper)
        assert_allclose(check.lower, f.T @ np.linalg.solve(a.toarray(), f), rtol=1e-13)

    def test_scale_before_squaring_the_remainder(self):
        for alpha, force, expected in [(1e-300, 1e-170, 1e-40), (1e270, 1e170, 1e70)]:
            a = csr_matrix([[alpha]])
            check = compliance_bounds(a, [force], [0], eigenvalue_floor=alpha)
            assert_allclose(check.upper, [[expected]], rtol=1e-14, atol=0)

    def test_zero_residual_and_in_place_probe(self):
        a, f = eye(2, format="csr"), np.array([2.0, -1.0])

        def probe(r):
            r *= 17
            return r

        for directions in (None, probe, [0, 0]):
            check = compliance_bounds(a, f, f, directions=directions, eigenvalue_floor=1)
            self.assertEqual(check.rank, 0)
            assert_array_equal(check.lower, [[5]])
            assert_array_equal(check.lower, check.upper)
        check = compliance_bounds(a, f, [0, 0], directions=probe)
        assert_allclose(check.gain, [[5]])

    def test_reject_invalid_inputs_and_negative_energy(self):
        a, f = eye(2, format="csr"), [1, 0]
        for bad in (a.tocsc(), a.astype(complex), csr_matrix([[1, 1e-16], [0, 1]])):
            with self.assertRaises(ValueError):
                compliance_bounds(bad, f, f)
        for alpha in (0, True, np.nan, np.inf, -0.1, 1.1):
            with self.assertRaises(ValueError):
                compliance_bounds(a, f, f, eigenvalue_floor=alpha)
        for bad in ([1j, 1], [np.inf, 1], [1], np.zeros((2, 0))):
            with self.assertRaises(ValueError):
                compliance_bounds(a, f, f, directions=bad)
        with self.assertRaises(ValueError):
            compliance_bounds(a, f, np.eye(2))
        with self.assertRaises(ArithmeticError):
            compliance_bounds(csr_matrix([[1, 2], [2, 1]]), f, f, directions=[1, -1])
