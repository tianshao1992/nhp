"""Petrov & Ewins (2003) / Verify units, preload, phase and response measures."""

import unittest
from importlib import import_module

import numpy as np

from nhp import NewtonSolver

cases = import_module("examples.2003_friction_interface.cases")
report = import_module("examples.2003_friction_interface.run")


def solve(problem, omega=6.98):
    solver = NewtonSolver(problem, max_iter=30, max_err=1e-10)
    q = solver.solve_w_X(problem.scalar(omega))
    return q.numpy().reshape(1, 11, 2, problem.Nf)


class FrictionInterfaceTest(unittest.TestCase):
    def test_rigid_limit_seed_at_zero_gap(self):
        omega, stiffness = 20, 2.4e6
        q = cases.zero_gap_seed(omega, stiffness)
        problem = cases.normal(0, stiffness)
        residual, _ = problem.equilibrium(q, problem.scalar(omega), False)
        self.assertLess(residual.abs().max().item(), 1e-7)
        low, high = report.extrema(q.numpy().reshape(1, problem.Nh, 2))
        self.assertAlmostEqual(low[0], -0.769714, places=5)
        self.assertAlmostEqual(high[0], 0.000840, places=5)

    def test_permanent_contact(self):
        # Contact never opens at this frequency, even without the preload offset.
        for balanced, expected in [(True, 0), (False, -600 / 160)]:
            q = solve(cases.normal(-5, 120, balanced))
            self.assertAlmostEqual(q[0, 0, 0, 0], expected)
            amplitude = 100 / np.hypot(160 - 6.98**2, 0.4 * 6.98)
            self.assertAlmostEqual(np.linalg.norm(q[0, 1]), amplitude)
            self.assertLess(np.linalg.norm(q[0, 2:]), 1e-10)

    def test_fourier_extrema_include_dc_and_sign(self):
        q = np.zeros((2, 11, 2))
        q[:, 0, 0] = [-8, 3]
        q[0, 7] = [3, 4]
        low, high = report.extrema(q)
        np.testing.assert_allclose(low, [-13, 3], atol=1e-12)
        np.testing.assert_allclose(high, [-3, 3], atol=1e-12)

    def test_phase_changes_prescribed_contact(self):
        for phase, expected in [(0, 9.5241), (np.pi / 2, 13.5346)]:
            q = solve(cases.prescribed(300, 400, phase))
            low, high = report.extrema(q[:, :, :, 0])
            self.assertAlmostEqual(max(-low[0], high[0]), expected, places=3)

    def test_coupled_response_at_published_first_resonance(self):
        for balanced, expected in [(True, 8.99165), (False, 10.27388)]:
            q = solve(cases.coupled(balanced))
            low, high = report.extrema(q[:, :, :, 0])
            self.assertAlmostEqual(max(-low[0], high[0]), expected, places=4)
            self.assertGreater(np.linalg.norm(q[0, 1, :, 1]), 0)
