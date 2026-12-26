"""Compare interface updates with full refactorization and a rigid tie."""

import unittest
from unittest.mock import Mock

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu

from nhp.fem.ports import PortUpdate


class PortUpdateTests(unittest.TestCase):
    def test_shared_factor_with_mixed_stiffness_and_block_loads(self):
        a = diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(7, 7), format="csc")
        v = np.eye(7)[:, [0, 2, 6]] - np.eye(7)[:, [1, 3, 2]]
        b = np.arange(21.0).reshape(7, 3)
        lu = splu(a)
        for ports in (v, csr_matrix(v)):
            solve = Mock(wraps=lu.solve)
            update = PortUpdate(solve, ports)
            for rhs in (b[:, 0], b[:, :1], b):
                for k in ([0, 0, 0], [1, 0, 40], [3, 8, 2]):
                    x, force = update.solve(rhs, k)
                    ref = np.linalg.solve(a.toarray() + (v * k) @ v.T, rhs)
                    np.testing.assert_allclose(x, ref, atol=1e-13)
                    np.testing.assert_allclose(force, np.diag(k) @ v.T @ ref, atol=1e-13)
                    np.testing.assert_array_equal(force[np.asarray(k) == 0], 0)
            self.assertEqual(solve.call_count, 1 + 3 * 3)

    def test_sweep_uses_two_block_solves_and_matches_augmented_equations(self):
        a = np.diag([2.0, 5.0, 4.0])
        v = np.array([[1.0, 0.0], [-1.0, 1.0], [0.0, -1.0]])
        b = np.eye(3)[:, :2]
        solve = Mock(side_effect=lambda rhs: np.linalg.solve(a, rhs))
        update = PortUpdate(solve, v)
        cases = [np.array([k, 1e3]) for k in (1.0, 1e8, 1e20, 1e150)]
        for k, (x, force) in zip(cases, update.sweep(b, cases), strict=True):
            saddle = np.block([[a, v], [v.T, -np.diag(1 / k)]])
            ref = np.linalg.solve(saddle, np.vstack([b, np.zeros((2, 2))]))
            np.testing.assert_allclose(np.vstack([x, force]), ref, atol=1e-14)
        self.assertEqual(solve.call_count, 2)

    def test_unresolved_gap_still_has_a_finite_reaction(self):
        # As k → ∞ the tie enforces x₁ = x₂. Verify equilibrium without k (x₁ − x₂).
        a = np.diag([2.0, 3.0])
        v = np.array([[1.0], [-1.0]])
        b = np.array([1.0, 0.0])
        update = PortUpdate(lambda rhs: np.linalg.solve(a, rhs), v)
        x, force = update.solve(b, [1e200])
        np.testing.assert_allclose(x, [0.2, 0.2], atol=1e-15)
        np.testing.assert_allclose(force, [0.6], atol=1e-15)
        np.testing.assert_allclose(a @ x + v @ force, b, atol=1e-15)

    def test_mixed_units_and_dependent_ports(self):
        update = PortUpdate(np.copy, np.diag([1e-40, 1e40]))
        x, force = update.solve([2, 4], [1e80, 1e-80])
        np.testing.assert_allclose(x, [1, 2])
        np.testing.assert_allclose(force, [1e40, 2e-40], atol=0)
        duplicate = PortUpdate(np.copy, [[1, 1], [0, 0]])
        _, force = duplicate.solve([3, 0], [1, 1])
        np.testing.assert_allclose(force, [1, 1])
        with self.assertRaisesRegex(np.linalg.LinAlgError, "dependent"):
            duplicate.solve([3, 0], [1e20, 1e20])

    def test_reject_invalid_inputs(self):
        for v in ([], [[0]], [[1j]], [[np.inf]], np.ones((2, 0))):
            with self.assertRaises(ValueError):
                PortUpdate(np.copy, v)
        update = PortUpdate(np.copy, [[1], [0]])
        for bad in ([-1], [np.nan], [np.inf], [1j], [1, 2], [[1]], 1):
            with self.assertRaises(ValueError):
                update.solve([1, 0], bad)
        for bad in ([1], [np.nan, 1], [1, 2j], np.ones((2, 0))):
            with self.assertRaises(ValueError):
                update.solve(bad, [1])
