"""局部校正、多起点和消去法 / Verification on a three-root Duffing section."""

import unittest

import numpy as np
import torch

from nhp import CubicSearch, HarmonicBalance, HarmonicLoad, HBConfig, LMSolver, Model, SolverError
from nhp.discovery import DeflationPole, deflate, multistart, stratified_starts
from nhp.forces import Cubic
from nhp.local import solve_lm


class DiscoveryTests(unittest.TestCase):
    def test_lm_polish_compensates_a_lost_increment_with_a_smaller_coordinate(self):
        def f(x):
            return np.array([1e12 * ((x[0] - 1) + x[1] - 1e-17), x[1]])

        def jac(x):
            return np.array([[1e12, 1e12], [0.0, 1.0]])

        # Adding 1e−17 to 1 rounds back to 1. The second coordinate can carry it.
        with self.assertRaises(SolverError):
            solve_lm(f, jac, [1.0, 0.0])
        with self.assertRaises(SolverError):
            solve_lm(f, jac, [1.0, 0.0], max_nfev=2, polish=True)
        x = solve_lm(f, jac, [1.0, 0.0], polish=True)
        self.assertLess(np.linalg.norm(f(x), np.inf), 1e-15)
        self.assertEqual(x[0], 1.0)
        self.assertGreater(x[1], 0.0)

    def test_lm_polish_requires_actual_decrease_and_checks_the_original_tolerance(self):
        def jac(x):
            return np.array([[1e12, 1e12], [0.0, 1.0]])

        # An inconsistent tangent predicts improvement, but the residual never decreases.
        with self.assertRaises(SolverError) as caught:
            solve_lm(lambda x: np.array([-1e-5, 0.0]), jac, [1.0, 0.0], polish=True)
        self.assertEqual(caught.exception.info.residual_norm, 1e-5)
        with self.assertRaises(SolverError):
            solve_lm(lambda x: x**2 + 1, lambda x: np.diag(2 * x), [0.0], polish=True)

    def test_lm_rejects_stationary_nonroot(self):
        with self.assertRaises(SolverError) as caught:
            solve_lm(lambda x: x**2 + 1, lambda x: np.diag(2 * x), [0.0])
        self.assertFalse(caught.exception.info.converged)
        self.assertEqual(caught.exception.info.residual_norm, 1.0)

    def test_lm_unbalanced_resonance_reports_physical_and_scaled_residuals(self):
        problem = HarmonicBalance(
            Model(K=1, C=0, M=1),
            HarmonicLoad((0,), cosine=20),
            Cubic((0,), 0),
            HBConfig(1, 16, "analytic"),
        )
        solver = LMSolver(problem)
        with self.assertRaises(SolverError) as caught:
            solver.solve_w_X(1.0)
        self.assertIs(caught.exception.info, solver.last_info)
        self.assertEqual(solver.last_info.residual_norm, 20)
        self.assertEqual(solver.last_info.scaled_residual, 1)
        with self.assertRaises(ValueError):
            solver.solve_w_X(0)

    def test_deflation_recovers_two_other_hb_roots(self):
        for backend in ("analytic", "ad"):
            problem = HarmonicBalance(
                Model(K=1, C=0.1, M=1),
                HarmonicLoad((0,), cosine=0.3),
                Cubic((0,), 1),
                HBConfig(1, 16, backend),
            )
            w = 1.4
            solver = LMSolver(problem, max_err=1e-11)
            known = solver.solve_w_X(w)
            self.assertTrue(solver.last_info.converged)
            r, j = solver.equations(w)
            f, g = deflate(r, j, [known])
            start = known.numpy().ravel()
            with self.assertRaises(DeflationPole):
                f(start)

            # 从同一根两侧启动，两者分别收敛到剩下的两个解。
            seeds = (factor * start for factor in [1, 0.5, 1.2, 1.2])
            found = multistart(seeds, lambda x: solve_lm(f, g, x))
            self.assertEqual(sorted(hits for _, hits in found), [1, 2])
            reference = CubicSearch(problem).roots(w)
            torch.testing.assert_close(known, reference[0])
            for (q, _), root in zip(
                sorted(found, key=lambda pair: np.linalg.norm(pair[0])), reference[1:], strict=True
            ):
                self.assertLess(np.linalg.norm(r(q), np.inf), 1e-10)
                torch.testing.assert_close(problem.coefficients(q), root)

    def test_deflated_jacobian_and_poles(self):
        def residual(x):
            return x**2 - 1

        def jacobian(x):
            return np.diag(2 * x)

        f, j = deflate(residual, jacobian, [[1, 1], [-1, 1]], scale=0.7)
        x = np.array([0.3, 0.7])
        dx = np.eye(2) * 1e-6
        centered = np.column_stack([(f(x + d) - f(x - d)) / 2e-6 for d in dx])
        np.testing.assert_allclose(j(x), centered, atol=1e-8)
        with self.assertRaises(DeflationPole):
            j([1.0, 1.0])
        with self.assertRaises(ValueError):
            deflate(residual, jacobian, [[1, 1]], scale=0)

    def test_stratified_radii_and_state_clustering(self):
        starts = list(stratified_starts([0, 0], 3, 9, seed=42, weights=[1, 4]))
        self.assertEqual(len(starts), 27)
        radii = np.linalg.norm(starts, axis=1)
        np.testing.assert_array_equal(np.floor(radii), np.repeat([0, 1, 2], 9))
        # Equal amplitude does not imply equal phase.
        roots = multistart([[1, 0], [0, 1], None, [1, 1e-10]], lambda x: x)
        self.assertEqual([n for _, n in roots], [2, 1])
        with self.assertRaises(ValueError):
            list(stratified_starts([0, 0], 1, 3, seed=42, weights=[1, 0]))
        with self.assertRaises(ValueError):
            list(stratified_starts([0], 1, 1.1, seed=42))
