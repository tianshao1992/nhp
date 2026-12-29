"""Periodic interpolation and an independent physical-space generator."""

import unittest

import numpy as np
from scipy.optimize import linear_sum_assignment

from research.mistuning.lp350 import close_ring, envelope, gain, pattern


class SteamTests(unittest.TestCase):
    def test_periodic_seam_and_slope_bounds(self):
        measured = np.array([[0, 1], [1, -1], [0, 1], [2, 2], [2, -1]], float)
        angle, value, lo, hi = close_ring(measured, 12)
        np.testing.assert_array_equal(angle, np.arange(0, 360, 30))
        np.testing.assert_allclose(value[0], [1, 0])
        np.testing.assert_allclose(value[3::3], measured[1:4])
        for actual in (lo, hi):
            np.testing.assert_allclose(actual[::3], value[::3])
        self.assertTrue(np.all(value >= lo - 1e-14) and np.all(value <= hi + 1e-14))
        _, _, lower, upper = close_ring(measured, 12, slope_factor=2)
        self.assertTrue(np.all(lower <= lo) and np.all(upper >= hi))
        for side in (0, 1):
            _, cubic, *_ = close_ring(measured, 94, seam=side, cubic=True)
            np.testing.assert_allclose(cubic[0], measured[-side])
        self.assertEqual(measured[0, 0], 0)
        with self.assertRaises(ValueError):
            close_ring(measured, 94, slope_factor=0.5)

    def test_asymmetric_waves_and_physical_eigenvalues(self):
        damping = np.array([0.01, 0.02, -0.03, 0.06, 0.01, -0.02])
        n = len(damping)
        offset = 0.015 * pattern(n)
        poles, power = envelope(damping, offset)
        u = np.exp(-2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n) / np.sqrt(n)
        direct = 1j * np.diag(offset) - (u * damping) @ u.conj().T
        vals, vecs = np.linalg.eig(direct)
        i, j = linear_sum_assignment(abs(vals[:, None] - poles))
        np.testing.assert_allclose(vals[i], poles[j], atol=1e-14)
        np.testing.assert_allclose(
            abs(u.conj().T @ vecs[:, vals.real.argmax()]) ** 2, power, atol=1e-12
        )
        self.assertLess(poles.real.max(), -damping.min())
        self.assertAlmostEqual(damping @ power, -poles.real.max())

    def test_damping_shift_and_transient_growth(self):
        # Two damped eigenvalues, but one initially growing direction.
        aero = [-0.03, 0.02]
        delta = [-0.04, 0.04]
        z = [0.02, 0.01, 0.04]
        cycles = np.linspace(0, 20, 81)
        self.assertLess(envelope(aero, delta)[0].real.max(), min(z))
        value = gain(aero, delta, z, cycles)
        np.testing.assert_allclose(value, gain(aero, delta, z, cycles, direct=True), rtol=1e-12)
        self.assertGreater(value[0].max(), 1)
        self.assertEqual(value[2].max(), 1)
        for grid in ([0, 1, 1.5], [1, 2], [0, 0], [0, np.nan]):
            with self.assertRaises(ValueError):
                gain(aero, delta, z, grid)

    def test_uniform_detuning_does_not_stabilize(self):
        poles, weights = envelope([0.01, -0.02, 0.03], [0.1] * 3)
        self.assertAlmostEqual(poles.real.max(), 0.02)
        np.testing.assert_allclose(poles.imag, 0.1)
        self.assertEqual(weights.argmax(), 1)
        for wrong in ([1], [1j, 0], [0, np.inf]):
            with self.assertRaises(ValueError):
                envelope([1, 2], wrong)
