"""Compare sampled two-tangent sweeps with the reference and a circular slip solution."""

import unittest
from importlib.util import find_spec

import numpy as np

from nhp.forces.jenkins import _cycle, _pair_seed
from nhp.forces.jenkins_tangent import _sweep


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class WarpJenkinsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp

        from nhp.forces.warp_jenkins import WarpReturn

        cls.ops = [WarpReturn("cpu")]
        if wp.is_cuda_available():
            cls.ops.append(WarpReturn("cuda:0"))

    def test_two_axes_open_arc_and_endpoint_derivatives(self):
        # Sliding after the first corner produces [1,1]/sqrt(2), not independent clips.
        e = np.array([[[0, 2, 2, 0], [0, 0, 1, 0]], [[0, 0, 1, 1], [1, 2, 1, 0]]], float)
        radius = np.array([[0, 1, 1, 0], [0, 3, 3, 0]], float)
        offset = -e[:, :, 0]
        force, end, slip = _cycle(e, radius, offset)
        np.testing.assert_allclose(force[0, :, 2], 1 / np.sqrt(2))
        np.testing.assert_array_equal(slip, [True, False])
        dx = np.random.default_rng(42).normal(size=(2, 4, 3, 9))
        args = (e, radius, force, dx, 0.3, np.full(2, 1e-10), False)
        expected, bad = _sweep(*args)
        self.assertFalse(bad.any())
        for op in self.ops:
            actual, final, sliding = op.cycle(e, radius, offset)
            np.testing.assert_allclose(actual, force, atol=1e-14, rtol=0)
            np.testing.assert_allclose(final, end, atol=1e-14, rtol=0)
            np.testing.assert_array_equal(sliding, slip)
            tangent, flags = op.sweep(*args)
            np.testing.assert_array_equal(flags, bad)
            np.testing.assert_array_equal(tangent[:, [0, -1]], 0)
            np.testing.assert_allclose(tangent, expected, atol=1e-13, rtol=0)

    def test_periodic_sliding_derivative_includes_initial_force(self):
        # T = exp(i*(theta+phi)), phi = acos(cos(pi/m)/rho) - pi/m.
        m = 64
        theta = np.arange(m) * (2 * np.pi / m)
        unit = np.array([np.cos(theta), np.sin(theta)])
        rho = np.array([1.2, 1.7])
        x = np.cos(np.pi / m) / rho
        angle = theta + (np.arccos(x) - np.pi / m)[:, None]
        force = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        dphi = x / (rho * np.sqrt(1 - x * x))
        analytic = np.stack([-np.sin(angle), np.cos(angle)], axis=2) * dphi[:, None, None]
        e = rho[:, None, None] * unit
        radius = np.ones((2, m))
        offset = (force - e)[:, :, -1]
        # All sites share a broadcast derivative batch. Column 0 perturbs rho.
        dx = np.random.default_rng(18).normal(size=(1, m, 3, 3))
        dx[0, :, 0, 0], dx[0, :, 1:, 0] = 0, unit.T
        args = (e, radius, force, dx, 1.0, np.full(2, 1e-10), True)
        expected, bad = _sweep(*args)
        self.assertFalse(bad.any())
        for op in self.ops:
            actual, end, slip = op.cycle(e, radius, offset)
            self.assertTrue(slip.all())
            np.testing.assert_allclose(actual, force, atol=1e-13, rtol=0)
            np.testing.assert_allclose(end, offset, atol=1e-13, rtol=0)
            dt, flags = op.sweep(*args)
            np.testing.assert_array_equal(flags, bad)
            np.testing.assert_allclose(dt, expected, atol=3e-13, rtol=0)
            np.testing.assert_allclose(dt[..., 0], analytic, atol=3e-13, rtol=0)

    def test_weak_contraction_retains_certified_offset(self):
        theta = np.arange(32) * np.pi / 16
        e = np.array([[(1 + 6e-5) * np.cos(theta), np.full(32, 5e-4)]])
        radius = np.ones((1, 32))
        offset = _pair_seed(e, radius)
        for op in self.ops:
            shear, end, slip = op.cycle(e, radius, offset)
            self.assertTrue(slip[0])
            np.testing.assert_allclose(shear[0, 1], 0, atol=1e-14)
            np.testing.assert_allclose(end, offset, atol=1e-14, rtol=0)
            dx = np.zeros((1, 32, 3, 1))
            dx[0, :, 2] = 1
            dt, bad = op.sweep(e, radius, shear, dx, 1, np.full(1, 1e-10), True)
            self.assertFalse(bad[0])
            np.testing.assert_array_equal(dt, 0)

    def test_ambiguous_switch_and_singular_closure(self):
        e = np.zeros((1, 2, 4))
        dx = np.zeros((1, 4, 3, 1))
        tol = np.full(1, 1e-10)
        for op in self.ops:
            # Never sliding gives Q=I. A switch inside an open arc is also ambiguous.
            self.assertTrue(op.sweep(e, np.ones((1, 4)), e, dx, 1, tol, True)[1][0])
            r = np.array([[0, 0, 1, 0]], float)
            self.assertTrue(op.sweep(e, r, e, dx, 1, tol, False)[1][0])
            with self.assertRaises(ValueError):
                op.cycle(e, -r, np.zeros((1, 2)))
            with self.assertRaises(ValueError):
                op.cycle(e, r, np.full((1, 2), np.nan))
            with self.assertRaises(ValueError):
                op.sweep(e, r, e, dx[:, :2], 1, tol, False)
