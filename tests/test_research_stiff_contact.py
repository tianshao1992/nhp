"""Zero gap at 20 rad/s, changing only the initialization strategy."""

import unittest
from importlib import import_module

import torch

from nhp import LMSolver, SolverError
from nhp.discovery import homotopy
from research.stiff_contact.run import OMEGA, TOL, model, trial


def stiffness(t):
    return model(5 * (2.4e6 / 5) ** t, "analytic")


class StiffContactTests(unittest.TestCase):
    def test_same_endpoint_as_the_reference_ramp(self):
        reference = import_module("examples.2003_friction_interface.cases").zero_gap_seed
        expected = reference(OMEGA, 2.4e6)
        for mode in ("analytic", "ad"):
            with self.subTest(mode=mode):
                attempts, path, q, duty, error = trial(2.4e6, mode)
                self.assertGreater(attempts[0]["scaled"], TOL)
                self.assertLessEqual(attempts[-1]["scaled"], TOL)
                self.assertEqual(path[-1]["t"], 1.0)
                self.assertAlmostEqual(duty, 0.0123666737, places=8)
                self.assertLessEqual(error, 100 * TOL)
                torch.testing.assert_close(q, expected, atol=1e-9, rtol=1e-8)

    def test_backtracking_starts_from_last_accepted_solution(self):
        path = list(homotopy(stiffness, OMEGA, steps=1, max_iter=16, max_err=TOL))
        self.assertEqual((path[0][0], path[-1][0]), (0, 1))
        self.assertGreater(len(path), 2)
        for (t, _, _), (u, q, info) in zip(path, path[1:]):
            self.assertLess(t, u)
            self.assertTrue(info.converged)
            p = stiffness(u)
            residual, _ = p.equilibrium(q, p.scalar(OMEGA), False)
            self.assertLessEqual(residual.abs().max().item(), 100 * TOL)
        with self.assertRaises(SolverError):
            list(homotopy(stiffness, OMEGA, steps=1, min_step=1, max_iter=16))

    def test_validation_and_lm_path(self):
        for args in (dict(steps=0), dict(steps=1.5), dict(min_step=0)):
            with self.assertRaises(ValueError):
                list(homotopy(stiffness, OMEGA, **args))
        path = list(homotopy(lambda t: stiffness(t / 10), OMEGA, steps=2, solver=LMSolver))
        self.assertEqual([t for t, _, _ in path], [0, 0.5, 1])
