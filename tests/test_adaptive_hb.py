"""Single-frequency order refinement on linear, odd-symmetric and unilateral systems."""

import unittest

import torch

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver, SolverError
from nhp.forces import Cubic, Gap
from nhp.harmonic import AdaptiveHB


def oscillator(force, derivatives="analytic"):
    return HarmonicBalance(
        Model(M=1, C=0.2, K=10),
        HarmonicLoad((0,), sine=2),
        force,
        HBConfig(harmonics=1, samples=64, derivatives=derivatives),
    )


class AdaptiveHBTests(unittest.TestCase):
    def test_linear_response_preserves_dc_phase_and_warm_start(self):
        p = HarmonicBalance(
            Model(M=[[1, 0], [0, 1]], C=[[0.2, 0], [0, 0.2]], K=[[10, -2], [-2, 10]]),
            HarmonicLoad((0, 1), sine=(2, -2), dc=1),
            Cubic((0,), k=0),
            HBConfig(harmonics=1, samples=64),
        )
        result = AdaptiveHB().solve(p, 2)
        self.assertTrue(result.converged)
        self.assertEqual([s.harmonics for s in result.history], [1, 3])
        self.assertEqual(result.history[-1].iterations, 0)
        self.assertEqual(result.history[-1].tail, 0)
        # Symmetric static mode K=8, antisymmetric dynamic mode K=12.
        x = -2j / (12 - 2**2 + 0.4j)
        q = result.coefficients
        expected = q.new_tensor([[1 / 8, 1 / 8, 0, 0, x.real, -x.real, -x.imag, x.imag] + [0] * 8])
        torch.testing.assert_close(q, expected)
        self.assertEqual(p.Nh, 2)
        self.assertIsNot(result.problem.fn, p.fn)

    def test_even_harmonic_alone_cannot_certify_an_odd_response(self):
        for method in ("analytic", "ad"):
            with self.subTest(method=method):
                p = oscillator(Cubic((0,), k=2), method)
                result = AdaptiveHB(orders=(1, 2, 3, 5, 7)).solve(p, 2)
                first, even, third, fifth = result.history
                self.assertIsNone(first.change)
                self.assertLess(even.change, even.tolerance)
                self.assertFalse(even.passed)
                self.assertEqual(third.reference, 1)
                self.assertGreater(third.tail, third.tolerance)
                self.assertTrue(fifth.passed)
                self.assertEqual(result.problem.config.derivatives, method)
                direct = NewtonSolver(result.problem, max_err=1e-12).solve_w_X(2)
                torch.testing.assert_close(result.coefficients, direct, atol=1e-10, rtol=1e-9)

    def test_converged_newton_does_not_certify_truncation(self):
        p = oscillator(Gap((0,), g=0.1, k=1, integration="event"))
        low = NewtonSolver(p, max_err=1e-10).solve_w_X(2)
        result = AdaptiveHB(orders=(1, 3), rtol=1e-8).solve(p, 2, initial=low)
        self.assertFalse(result.converged)
        self.assertEqual(result.history[0].iterations, 0)
        last = result.history[-1]
        self.assertLessEqual(last.residual, 1e-10)
        self.assertGreater(last.change, last.tolerance)
        self.assertAlmostEqual(last.tail, result.coefficients[:, low.numel() :].norm().item())
        self.assertEqual(result.problem.fn.integration, "event")

    def test_failed_newton_propagates(self):
        with self.assertRaises(SolverError) as raised:
            AdaptiveHB(max_iter=0).solve(oscillator(Cubic((0,), k=2)), 2)
        self.assertFalse(raised.exception.info.converged)

    def test_invalid_configuration(self):
        for orders in ((1,), (2, 1), (1, 1), (0, 3), (True, 3), (1, 3.5)):
            with self.assertRaises(ValueError):
                AdaptiveHB(orders=orders)
        for options in (dict(atol=-1), dict(rtol=float("nan")), dict(max_iter=-1), dict(max_err=0)):
            with self.assertRaises(ValueError):
                AdaptiveHB(**options)
        p = oscillator(Cubic((0,), k=0))
        with self.assertRaisesRegex(ValueError, "samples"):
            AdaptiveHB(orders=(1, 32)).solve(p, 2)
