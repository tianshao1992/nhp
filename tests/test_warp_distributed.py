"""Check the full two-axis contact path, moving-grid products and rejected corrections."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from nhp.forces.jenkins import Law
from nhp.forces.jenkins_tangent import TangentError
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import pairs, phasors


def mixed():
    # Nonreciprocal transfer, partial opening, permanent slip, stick and unequal areas.
    rng = np.random.default_rng(5)
    g = 0.02 * (rng.normal(size=(4, 9, 9)) + 1j * rng.normal(size=(4, 9, 9)))
    g[0] = g[0].real
    q = rng.normal(size=(3, 3, 7)) * 0.04
    q[:, 0, 1] = [0.25, 1.2, 0.13]
    q[:, 1, 1] = [1.8, 0.6, 0.03]
    q[:, 2, 2] = [0.93, 1.3, 0.04]
    return g, phasors(q).reshape(4, 9), np.array([0.2, 0.3, 0.5]), Law(1.1, 0.7, 0.85, 0.46, 32)


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class WarpDistributedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp

        from nhp.harmonic.warp_distributed import WarpJenkinsBalance

        cls.model = WarpJenkinsBalance
        cls.devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])

    def test_newton_and_replay(self):
        data = mixed()
        grid = PhaseGrid(2, 0.13)
        eq = JenkinsBalance(*data, grid=grid)
        target = eq.newton()
        for device in self.devices:
            test = self.model(*data, grid=grid, device=device)
            result = test.newton()
            self.assertGreater(result.opened[1], 0)
            self.assertTrue(result.slipped[0])
            self.assertFalse(result.slipped[2])
            np.testing.assert_allclose(result.displacement, target.displacement, atol=1e-10, rtol=0)
            np.testing.assert_allclose(result.work, target.work, atol=1e-10, rtol=0)
            q = pairs(result.displacement.reshape(eq.free.shape))
            np.testing.assert_allclose(
                grid.reaction(q, eq.area, eq.law), result.reaction, atol=2e-12, rtol=0
            )
            self.assertLess(np.max(abs(eq.residual(q))), 1e-10)
            with self.assertRaises(ArithmeticError):
                test.newton(limit=0)
            self.assertEqual(test.newton(result.displacement, limit=0).iterations, 0)

    def test_jacobian_transpose_and_linear_solves(self):
        data = mixed()
        q = pairs(data[1])
        x, y = np.random.default_rng(98).normal(size=(2, q.size))
        for device in self.devices:
            for grid in (PhaseGrid(None, 0.3), PhaseGrid(2, -0.19)):
                ref = JenkinsBalance(*data, grid=grid)
                a = ref.linearize(q)
                b = self.model(*data, grid=grid, device=device).linearize(q)
                np.testing.assert_allclose(a.residual, b.residual, atol=1e-13)
                dx = 1e-7 * x.reshape(q.shape)
                fd = (ref.residual(q + dx) - ref.residual(q - dx)) / (2e-7)
                np.testing.assert_allclose(b.jacobian @ x, fd.ravel(), atol=1e-8, rtol=1e-8)
                self.assertAlmostEqual(x @ (b.jacobian.T @ y), y @ (b.jacobian @ x), places=11)
                for transpose in (False, True):
                    op = a.jacobian.T if transpose else a.jacobian
                    rhs = y.reshape(q.shape)
                    z = b.solve(rhs, transpose=transpose)
                    self.assertLess(np.linalg.norm(op @ z.ravel() - y), 2e-10 * np.linalg.norm(y))
                    np.testing.assert_allclose(
                        z, a.solve(rhs, transpose=transpose), rtol=1e-8, atol=1e-9
                    )
                for key, partial in a.partials.items():
                    np.testing.assert_allclose(partial, b.partials[key], atol=1e-12)

    def test_true_defect_and_real_input(self):
        data = mixed()
        eq = self.model(*data, device="cpu")
        q = pairs(data[1])
        lin = eq.linearize(q)
        data[0][:] = 0
        self.assertGreater(np.linalg.norm(eq.g), 0)
        np.testing.assert_array_equal(lin.solve(np.zeros_like(q)), 0)
        for b in (q.ravel(), q * 1j, q * np.nan):
            with self.assertRaises(ValueError):
                lin.solve(b)
        with patch("nhp.harmonic.warp_distributed.gmres", return_value=(1, 0.0, 1e-10)):
            with self.assertRaisesRegex(ArithmeticError, "Unresolved"):
                lin.solve(q)

    def test_reject_chord_and_grazing(self):
        g = np.zeros((2, 3, 3))
        free = np.zeros((2, 3))
        law = Law(1.0, 1.0, 1.0, 1.0, 32)
        with self.assertRaisesRegex(ValueError, "return"):
            self.model(g, free, [1.0], replace(law, method="chord"), device="cpu")
        free[1, 0] = 1
        eq = self.model(g, free, [1.0], law, device="cpu")
        with self.assertRaises(TangentError):
            eq.linearize(pairs(free))
