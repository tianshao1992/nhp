"""A two-harmonic family with an analytic entry, minimum and slip duration."""

import unittest
from math import acos, pi

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from research.mistuning.impeller_joint import Ports
from research.mistuning.impeller_order_arc import GainArc, OrderLink
from research.mistuning.impeller_slip import SlipWindow, slip_section


def reference(gain):
    return np.array([[0.0, 0.0], [0.0, -1j], [gain, 0.0]], complex)


def model(preload=0.0, scale=0.13):
    # One-way manufactured port: y=sin(t), x=gain*cos(2t). The second
    # normal reaction harmonic is -2*ky/(3*pi) for the half-wave sine.
    ky = 10.0 / 3.0
    ports = Ports(1.0, np.zeros(1), np.eye(2), reference(0) * 1e-6, np.zeros((3, 2, 2)))
    ports.flex[-1, 0, 1] = 3 * pi / (2 * ky) * 1e-6
    return GainArc(OrderLink(ports, 2, ky, preload=preload), scale=scale)


class MarginTests(unittest.TestCase):
    def setUp(self):
        self.arc = model()
        self.window = SlipWindow((-0.15, 0.15), (1.25, 1.89))
        self.ky = self.arc.link.ky

    def test_closed_form_width_on_either_side(self):
        for m in (0.02, 1e-6, -1e-6, -1e-4, -0.02):
            g = (1 - m) / 2
            result = self.window.measure(reference(g), self.ky)
            self.assertAlmostEqual(result.value, m, delta=2e-15)
            self.assertAlmostEqual(result.entry, 0.0, delta=1e-14)
            self.assertAlmostEqual(result.minimum, pi / 2, delta=1e-13)
            self.assertAlmostEqual(result.curvature, 4 * g - 1, delta=1e-13)
            exact = acos(1 / (2 * g)) if m < 0 else 0.0
            self.assertAlmostEqual(result.width, exact, delta=1e-11)

    def test_motion_derivative_includes_entry_shift(self):
        q = reference(0.48)
        q[1, 0] = -0.12j
        m = self.window.measure(q, self.ky)
        self.assertFalse(m.gradient.flags.writeable)
        self.assertAlmostEqual(m.gradient[1], 1.12, delta=1e-12)
        for k in range(12):
            if k in (2, 3):
                continue
            d = np.zeros_like(q)
            d[k // 4, k % 2] = -1j if (k % 4) >= 2 else 1
            a = self.window.measure(q + 1e-6 * d, self.ky).value
            b = self.window.measure(q - 1e-6 * d, self.ky).value
            self.assertAlmostEqual((a - b) / 2e-6, m.gradient[k], delta=1e-8)

    def test_two_directions_and_two_scales_exclude_the_grazing_point(self):
        for scale, sign in ((0.13, 1), (2.1, -1)):
            arc = model(scale=scale)
            initial = (1 - 0.02 * sign) / 2
            p = arc.start(initial, reference(initial))
            for target in (0.01, 1e-5, -1e-5, -0.01):
                goal = sign * target
                p = slip_section(arc, p, self.window, goal, radius=0.1)
                g = (1 - goal) / 2
                self.assertAlmostEqual(p.gain, g, delta=2e-10)
                q, r, y = p.equilibrium.solution
                assert_allclose(q, reference(g), atol=2e-10)
                assert_allclose(y * 1e6, q, atol=1e-12)
                self.assertAlmostEqual(r[-1, 1].real, -2 * self.ky / (3 * pi), delta=1e-10)

    def test_no_update_on_radius_or_iteration_failure(self):
        p = self.arc.start(0.49, reference(0.49))
        old = p.equilibrium.solution[0].copy()
        for opts, message in [
            (dict(radius=1e-5), "neighborhood"),
            (dict(radius=0.03, maxiter=1), "iteration limit"),
        ]:
            with self.assertRaisesRegex(ArithmeticError, message):
                slip_section(self.arc, p, self.window, -0.01, **opts)
            assert_array_equal(p.equilibrium.solution[0], old)

    def test_invalid_geometry_and_window_edges(self):
        q = reference(0.49)
        for interval in [
            ((0.1, 0.2), (1.5, 1.6)),
            ((-0.1, 0.1), (1.0, 1.1)),
            ((-0.1, 0.1), (1.565, 1.575)),
            ((-0.1, 0.1), (2.5, 3.5)),
        ]:
            with self.assertRaises(ArithmeticError):
                SlipWindow(*interval).measure(reference(0.51), self.ky)
        with self.assertRaises(ValueError):
            SlipWindow((0.0, 1.0), (0.1, 2.0))
        for invalid in (q.ravel(), q * np.nan, q[1:], q[:1], q[:, :1]):
            with self.assertRaises(ValueError):
                self.window.measure(invalid, self.ky)

    def test_incompatible_links_and_ambiguous_margins(self):
        p = self.arc.start(0.49, reference(0.49))
        with self.assertRaises(ValueError):
            slip_section(model(), p, self.window, 0.01, radius=0.01)
        for goal in (0, 1e-10, -1e-9, np.inf, np.nan):
            with self.assertRaises(ValueError):
                slip_section(self.arc, p, self.window, goal, radius=0.01)
        for opts in (dict(maxiter=0), dict(maxiter=True), dict(atol=0), dict(atol=np.inf)):
            with self.assertRaises(ValueError):
                slip_section(self.arc, p, self.window, 0.01, radius=0.01, **opts)

    def test_a_translated_cycle_needs_the_same_physical_entry(self):
        shift = 0.38
        q = reference(0.51) * np.exp(-1j * shift * np.arange(3))[:, None]
        phase = 2 * pi + shift
        window = SlipWindow((phase - 0.15, phase + 0.15), (phase + 1.25, phase + 1.89))
        metric = window.measure(q, self.ky)
        self.assertAlmostEqual(metric.value, -0.02, delta=1e-13)
        self.assertAlmostEqual(metric.entry, phase, delta=1e-12)
        self.assertAlmostEqual(metric.minimum, phase + pi / 2, delta=1e-12)
        self.assertAlmostEqual(metric.width, acos(1 / 1.02), delta=1e-12)
        with self.assertRaises(ArithmeticError):
            self.window.measure(q, self.ky)

    def test_invalid_preload_is_rejected_before_prediction(self):
        arc = model(preload=1.0)
        point = arc.start(0, reference(0))
        with self.assertRaisesRegex(ValueError, "zero preload"):
            slip_section(arc, point, self.window, 0.02, radius=0.02)
