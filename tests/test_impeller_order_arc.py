"""An independently integrated H2 contact turning point and negative controls."""

import unittest
from math import cos, pi, sin
from unittest.mock import Mock, patch

import numpy as np
from scipy.optimize import brentq

from research.mistuning.impeller_joint import Ports
from research.mistuning.impeller_order_arc import GainArc, OrderLink, trace


def reference(b):
    """Normal displacement -1 + 1.02 cos(t) + b cos(2t), pressure 2 [q]_+."""
    phi = brentq(lambda t: -1 + 1.02 * cos(t) + b * cos(2 * t), 0, pi)
    integral = (
        2
        / pi
        * (-sin(2 * phi) + 1.02 * (sin(phi) + sin(3 * phi) / 3) + b * (phi + sin(4 * phi) / 4))
    )
    slope = 2 / pi * (phi + sin(4 * phi) / 4)
    return b / (3 * integral), integral, slope


def motion(b):
    return np.array([[0.0, -1.0], [0.0, 1.02], [0.0, b]], complex)


class GainArcTests(unittest.TestCase):
    def setUp(self):
        ports = Ports(1.0, np.zeros(1), np.eye(2), 1e-6 * motion(0), np.zeros((3, 2, 2)))
        # Negative dynamic compliance (above a linear resonance), no static flexibility.
        ports.flex[-1, 1, 1] = -3e-6
        self.link = OrderLink(ports, 2, 2.0)
        self.arc = GainArc(self.link, scale=0.013)

    def test_smooth_turn_matches_one_dimensional_integral_and_both_sides(self):
        def critical(b):
            _, value, slope = reference(b)
            return value - b * slope

        bmax = brentq(critical, 0.04, 0.10)
        maximum = reference(bmax)[0]
        self.assertAlmostEqual(maximum, 0.86614591739, delta=1e-10)
        b = 0.04
        p = self.arc.start(reference(b)[0], motion(b))
        track = [p]
        for _ in range(42):
            old = p
            p = self.arc.advance(old, 0.001)
            track.append(p)
            q, r, _ = p.equilibrium.solution
            b = q[-1, 1].real
            gain, f, df = reference(b)
            self.assertAlmostEqual(p.gain, gain, delta=1e-8)
            self.assertAlmostEqual(r[-1, 1], f, delta=1e-8)
            np.testing.assert_allclose(q, motion(b), atol=1e-9)
            direction = p.direction
            self.assertGreater(direction[-4], 0)
            exact = (f - b * df) / (3 * f * f)
            self.assertAlmostEqual(
                direction[-1] / self.arc.scale / direction[-4], exact, delta=1e-6
            )
            self.assertGreater(direction @ old.direction, 0.99)
            self.assertAlmostEqual(np.linalg.norm(direction), 1.0, places=12)
            self.assertEqual(tuple(direction[2:4]), (0.0, 0.0))
        self.assertLess(maximum - max(point.gain for point in track), 1e-5)
        self.assertGreater(track[0].direction[-1], 0)
        self.assertLess(track[-1].direction[-1], 0)
        self.assertLess(track[-1].gain, maximum - 0.001)

    def test_force_bordered_derivative_includes_section_and_gain(self):
        gain = 0.42
        _, eq = self.arc._state(gain * self.arc.scale)
        normal = np.linspace(-0.2, 0.7, 13)
        normal[2:4] = 0
        r = np.zeros(12)
        r[9] = 0.017
        dr = np.linspace(-0.2, 0.4, 13)
        dr[2:4] = 0.0
        dr[-1] = 0.015

        def residual(step):
            a = gain * self.arc.scale + step * dr[-1]
            _, test = self.arc._state(a)
            f = r + step * dr[:-1]
            u = test.free - (test.blocks @ f.reshape(-1, 4, 1)).ravel()
            u[2:4] = 0
            return np.r_[f - test.reaction(u), normal @ np.r_[u, a]]

        x = eq.free - (eq.blocks @ r.reshape(-1, 4, 1)).ravel()
        jac, row = self.arc._force_system(eq, x, r, normal)
        diff = (residual(1e-6) - residual(-1e-6)) / 2e-6
        np.testing.assert_allclose(np.vstack([jac, row]) @ dr, diff, atol=5e-8)

    def test_reduction_near_zero_and_orientation(self):
        b = 1e-9
        p = self.arc.start(reference(b)[0], motion(b), sign=-1)
        lower = self.arc.lower(p)
        np.testing.assert_allclose(lower.solution[0], motion(0)[:-1], atol=1e-9)
        with self.assertRaisesRegex(ValueError, "decreasing"):
            self.arc.lower(self.arc.start(reference(b)[0], motion(b)))
        with self.assertRaisesRegex(ValueError, "decreasing"):
            self.arc.lower(self.arc.start(reference(0.04)[0], motion(0.04), sign=-1))

    def test_bad_domain_and_foreign_point_fail_without_overwrite(self):
        for scale in (0.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                GainArc(self.link, scale=scale)
        point = self.arc.start(0.0, motion(0))
        q0 = point.equilibrium.solution[0].copy()
        with self.assertRaisesRegex(ValueError, "another"):
            GainArc(self.link).advance(point, 0.001)
        for ds in (0.0, -1.0, np.inf):
            with self.assertRaises(ValueError):
                self.arc.advance(point, ds)
        with self.assertRaisesRegex(ArithmeticError, "interval"):
            self.arc.advance(point, 1.0)
        with self.assertRaisesRegex(ValueError, "H97"):
            next(trace(self.link, point.equilibrium))
        for invalid in (motion(0)[:-1], motion(0) + 0.1j, motion(0) * np.nan):
            with self.assertRaises(ValueError):
                self.arc.start(0.0, invalid)
        with self.assertRaisesRegex(ArithmeticError, "balanced"):
            self.arc.start(0.0, motion(0.001))
        with self.assertRaises(ValueError):
            point.direction[0] = 0
        np.testing.assert_array_equal(point.equilibrium.solution[0], q0)

    def test_trace_rejects_wrong_history_and_missing_entrance(self):
        link = Mock(order=98, ky=5e6, preload=0.0)
        source = Mock(ky=5e6, solution=(np.zeros((98, 2)),))
        link.walk.return_value = iter(())
        with patch("research.mistuning.impeller_order_arc._record") as record:
            record.return_value = {"events": 24}
            with self.assertRaisesRegex(ArithmeticError, "incoming"):
                next(trace(link, source))
            link.walk.assert_not_called()
            record.return_value = {"events": 42}
            with self.assertRaisesRegex(ArithmeticError, "entrance"):
                next(trace(link, source))

    def test_bad_reaction_polish_cannot_pass_as_motion_step(self):
        p = self.arc.start(reference(0.04)[0], motion(0.04))
        original = self.arc._polish

        def jump(*args):
            a, eq, z, sol = original(*args)
            z[0] += 0.01
            return a, eq, z, sol

        with patch.object(self.arc, "_polish", side_effect=jump):
            with self.assertRaisesRegex(ArithmeticError, "transverse"):
                self.arc.advance(p, 0.001)
        next_point = self.arc.advance(p, 0.001)
        self.assertGreater(next_point.gain, p.gain)
