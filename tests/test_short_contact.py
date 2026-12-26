"""Check narrow event panels without subtracting large Fourier moments."""

import unittest
from math import acos, cos, pi, sin

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad

from nhp.forces import Friction, Gap
from nhp.forces.analytic.friction import prepare as friction
from nhp.forces.analytic.gap import prepare as gap


class ShortContactTests(unittest.TestCase):
    def test_thin_pulse_across_zero_and_inside_period(self):
        level, k = 1 - 2.0**-36, 2.0**54
        alpha = acos(level)

        def pressure(t):
            return k * ((1 - level) - 2 * sin(t / 2) ** 2)

        mean = quad(pressure, 0, alpha)[0] / pi
        first = 2 * quad(lambda t: pressure(t) * cos(t), 0, alpha)[0] / pi
        for a, b in [(1, 0), (0, 1), (-1, 0)]:
            pairs = np.array([[0.0, 0.0], [a, b]])
            stop = gap(Gap([0], level, k, integration="event"), pairs[:, :, None], 128)
            expected = np.array([[mean, 0.0], [first * a, first * b]])
            assert_allclose(stop.force[:, :, 0], expected, rtol=2e-9, atol=1e-14)
            # Add the same clearance as a negative mean displacement.
            pairs[0, 0] = -level
            body = np.stack((np.zeros_like(pairs), pairs), axis=-1)
            law = Friction((0, 1), 1, k, 0, 0.3, integration="event")
            out = friction(law, body, 128)
            assert_allclose(out.force[:, :, 1], expected, rtol=2e-9, atol=1e-14)
            assert_allclose(out.force[:, :, 0], 0.0, atol=1e-15)

    def test_multi_order_pulse_and_gap_tangent(self):
        # u = cos θ + ¼ cos(2θ). Compare with a non-cancelling integral.
        k, height = 1e13, 2.0**-29
        level = 1.25 - height
        q = np.array([[0.0, 0.0], [0.0, 1.0], [-0.25, 0.0]])
        stop = gap(Gap([0], level, k, integration="event"), q[:, :, None], 128)
        alpha = acos((4 - 2 * height) ** 0.5 - 1)

        def pressure(t):
            return k * (height - 2 * sin(t / 2) ** 2 - 0.5 * sin(t) ** 2)

        for h, slot, sign in [(0, 0, 1), (1, 1, 1), (2, 0, -1)]:
            scale = (2 if h else 1) * sign / pi
            expected = scale * quad(lambda t: pressure(t) * cos(h * t), 0, alpha)[0]
            assert_allclose(stop.force[h, slot, 0], expected, rtol=1e-10)
        assert_allclose(stop.jacobian[0, 0], k * alpha / pi, rtol=1e-7)
