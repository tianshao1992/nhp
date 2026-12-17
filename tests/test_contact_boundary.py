"""Verify lift-off closure and the normal Floquet block independently in physical coordinates."""

import unittest
from math import tau

import numpy as np
from scipy.integrate import solve_ivp

from demo.contact_boundary import boundary, cycle


def integrate(x, n0, ky):
    w, phase, speed, _ = x
    initial = np.r_[-n0 / ky, speed, np.eye(2).ravel()]

    def rhs(t, state):
        y, v = state[:2]
        normal = max(0.0, n0 + ky * y)
        acc = 100 * np.sin(w * t + phase) - 0.4 * v - 80 * y - normal + n0
        j = np.array([[0, 1], [-80 - (ky if normal > 0 else 0), -0.4]])
        return np.r_[v, acc, (j @ state[2:].reshape(2, 2)).ravel()]

    period = tau / w
    sol = solve_ivp(
        rhs, (0, period), initial, method="DOP853", rtol=1e-11, atol=1e-12, max_step=period / 64
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    end = sol.y[:, -1]
    return end[:2] - initial[:2], end[2:].reshape(2, 2)


class ContactBoundaryTests(unittest.TestCase):
    def test_two_neutral_boundaries(self):
        for seed, frequency in [
            ([10.40, 5.67, 50, 5.1], 10.39581125),
            ([10.26, 0.81, 207, 3.68], 10.25934156),
        ]:
            x, row = boundary(seed)
            self.assertAlmostEqual(row["omega"], frequency, places=7)
            self.assertGreater(row["open_fraction"], 0.15)
            defect, direct = integrate(x, 300, 40)
            _, transition = cycle(x, 300, 40)
            np.testing.assert_allclose(defect, 0, atol=1e-7)
            np.testing.assert_allclose(transition, direct, atol=1e-6, rtol=1e-7)
            self.assertLess(abs(np.linalg.det(direct - np.eye(2))), 1e-6)

    def test_nonzero_targets_and_liouville_identity(self):
        for target in (-0.1, 0.1):
            x, row = boundary([10.40, 5.67, 50, 5.1], target=target)
            self.assertAlmostEqual(row["growth"], target, places=7)
            _, phi = cycle(x, 300, 40)
            self.assertAlmostEqual(np.linalg.det(phi), np.exp(-0.4 * tau / x[0]), places=10)
