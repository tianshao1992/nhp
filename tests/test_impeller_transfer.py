"""Independent H1/H2 integration and failure paths for the adjacent-order link."""

import unittest
from math import cos, pi, sin
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq

from research.mistuning import impeller_transfer as transfer
from research.mistuning.impeller_joint import Ports


def law_force(b):
    """Second cosine coefficient, qn = -1 + 1.4 cos(t) + b cos(2t)."""
    phi = brentq(lambda t: -1 + 1.4 * cos(t) + b * cos(2 * t), 0, pi)
    return (
        2
        / pi
        * (-sin(2 * phi) + 1.4 * (sin(phi) + sin(3 * phi) / 3) + b * (phi + sin(4 * phi) / 4))
    )


def root(scale):
    return brentq(lambda b: b + scale * 0.3 * law_force(b), -0.3, 0.05, xtol=1e-15)


class OrderLinkTests(unittest.TestCase):
    def setUp(self):
        self.ports = Ports(
            1.0,
            np.zeros(1),
            np.eye(2),
            1e-6 * np.array([[0.0, -1.0], [0.0, 1.4], [0.0, 0.0], [0.0, 0.0]]),
            1e-6 * np.array([np.diag([0.0, c]) for c in (0.0, 0.0, 0.3, 0.02)]),
        )
        self.link = transfer.OrderLink(self.ports, 2, 2.0)
        self.seed = np.array([[0.0, -1.0], [0.0, 1.4]], dtype=complex)

    def test_closed_form_and_independent_reduction_in_both_directions(self):
        original = self.ports.flex.copy()
        up = list(self.link.walk(self.seed))
        self.assertEqual(up[0].scale, 0)
        self.assertEqual(up[-1].scale, 1)
        down = list(self.link.walk(up[-1].point.solution[0]))
        self.assertEqual(down[0].scale, 1)
        self.assertEqual(down[-1].scale, 0)
        for attempt in up + down[:-1]:
            if attempt.point is None:
                self.assertTrue(attempt.failure)
                continue
            q, reaction, _ = attempt.point.solution
            exact = root(attempt.scale)
            self.assertAlmostEqual(q[-1, 1], exact, delta=1e-9)
            self.assertAlmostEqual(reaction[-1, 1], law_force(exact), delta=1e-8)
            self.assertLessEqual(attempt.point.motion_error, 1e-9)
            self.assertLessEqual(attempt.point.force_error, 1e-8)
        self.assertGreater(abs(up[0].point.solution[1][-1, 1]), 0.1)
        np.testing.assert_allclose(down[-1].point.solution[0], self.seed, atol=1e-9)
        np.testing.assert_array_equal(self.ports.flex, original)

    def test_tangent_uses_unscaled_operator_at_zero_and_midpoint(self):
        for scale in [0.0, 0.47]:
            arc = self.link.arc(scale)
            b = root(scale)
            guess = np.vstack([self.seed, [0, b]])
            point = transfer.run._correct(arc, 2.0, guess, 1)
            diff = self.link.tangent(arc, point)
            dx = 1e-5
            finite = (root(scale + dx) - root(scale - dx)) / (2 * dx)
            self.assertAlmostEqual(diff[-1, 1], finite, delta=1e-8)
            np.testing.assert_allclose(diff[:-1], 0.0, atol=1e-13)

    def test_budget_exhaustion_is_not_a_completed_order_transfer(self):
        steps = self.link.walk(self.seed, limit=1)
        self.assertEqual(next(steps).scale, 0.0)
        self.assertLess(next(steps).scale, 1.0)
        with self.assertRaisesRegex(ArithmeticError, "budget"):
            next(steps)

    def test_failure_halves_the_step_and_keeps_the_last_accepted_state(self):
        solve = transfer.run._correct
        calls = []

        def guarded(arc, k, q, sign):
            calls.append(q.copy())
            if len(calls) == 2:
                q[:] = np.nan
                raise ArithmeticError("rejected prediction")
            return solve(arc, k, q, sign)

        with patch.object(transfer.run, "_correct", side_effect=guarded):
            first, refused, retried, *rest = self.link.walk(self.seed)
        self.assertIsNone(refused.point)
        self.assertIn("rejected prediction", refused.failure)
        self.assertAlmostEqual(refused.scale, 2 * retried.scale)
        np.testing.assert_allclose(calls[2], (calls[0] + calls[1]) / 2, atol=1e-13)
        self.assertEqual(first.scale, 0)
        self.assertEqual(rest[-1].scale, 1)

    def test_step_floor_raises_after_rejected_prediction(self):
        steps = self.link.walk(self.seed, floor=0.005)
        next(steps)
        with patch.object(transfer.run, "_correct", side_effect=ArithmeticError("singular")):
            self.assertEqual(next(steps).failure, "singular")
            with self.assertRaisesRegex(ArithmeticError, "step floor"):
                next(steps)

    def test_foreign_force_and_invalid_configuration(self):
        for order in (True, 1, 4, -2):
            with self.assertRaises(ValueError):
                transfer.OrderLink(self.ports, order, 1.0)
        for ky in (0.0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                transfer.OrderLink(self.ports, 2, ky)
        for scale in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                self.link.arc(scale)
        for options in (dict(tolerance=0.0), dict(max_step=np.inf), dict(limit=False)):
            with self.assertRaises(ValueError):
                next(self.link.walk(self.seed, **options))
        with self.assertRaises(ValueError):
            next(self.link.walk(self.seed[:, :1]))
        self.ports.free[2, 1] = 1e-7
        with self.assertRaisesRegex(ValueError, "unforced"):
            transfer.OrderLink(self.ports, 2, 1.0)

    def test_turning_off_prediction_only_changes_the_newton_seed(self):
        solve = transfer.run._correct
        calls = []

        def observe(arc, k, q, sign):
            calls.append(q.copy())
            return solve(arc, k, q, sign)

        with patch.object(transfer.run, "_correct", side_effect=observe):
            baseline = list(self.link.walk(self.seed, predict=False))
        np.testing.assert_array_equal(calls[1], calls[0])
        predicted = list(self.link.walk(self.seed))
        self.assertNotEqual(np.linalg.norm(predicted[1].point.solution[0] - calls[0]), 0)
        for a, b in zip(baseline, predicted, strict=True):
            self.assertAlmostEqual(a.scale, b.scale, delta=1e-12)
            self.assertIsNotNone(a.point)
            self.assertAlmostEqual(a.point.solution[0][-1, 1], root(a.scale), delta=1e-9)
        self.assertGreater(baseline[1].correction_ratio, 0.0)
        self.assertLess(baseline[1].correction_ratio, 0.05)

    def test_log_has_both_legs_and_rejects_other_stiffness(self):
        import csv
        import io
        from contextlib import redirect_stdout
        from dataclasses import replace

        high = list(self.link.walk(self.seed))[-1].point
        with self.assertRaisesRegex(ValueError, "identical stiffness"):
            transfer.roundtrip(self.link, replace(high, ky=high.ky + 0.01))
        output = io.StringIO()
        with redirect_stdout(io.StringIO()):
            dq, dr = transfer.roundtrip(self.link, high, stream=output)
        self.assertLess(dq, 1e-9)
        self.assertLess(dr, 1e-8)
        records = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(records[0]["leg"], "outward")
        self.assertEqual(records[-1]["leg"], "return")
        self.assertEqual({row["order"] for row in records}, {"1", "2"})
        self.assertEqual(records[-1]["gain"], "1.0")
        self.assertGreater(float(records[-1]["peak_N"]), 0)
        self.assertIn("force_error_N", records[0])

    def test_invalid_prepared_operator_and_source(self):
        from dataclasses import replace

        for invalid in [
            dict(flex=self.ports.flex[..., :1]),
            dict(hz=np.nan),
            dict(p=np.eye(3)),
            dict(mass=np.array([-1.0])),
            dict(free=self.ports.free * np.nan),
        ]:
            with self.assertRaisesRegex(ValueError, "port"):
                transfer.OrderLink(replace(self.ports, **invalid), 2, 2.0)
        with self.assertRaisesRegex(ArithmeticError, "balanced"):
            next(self.link.walk(self.seed + 1e-4))
        with self.assertRaises(ValueError):
            next(self.link.walk(self.seed, predict=None))

    def test_foreign_point_cannot_supply_a_tangent(self):
        other = transfer.OrderLink(self.ports, 2, 3.0)
        arc = self.link.arc(0.0)
        point = transfer.run._correct(arc, 2.0, np.vstack([self.seed, [0, 0]]), 1)
        with self.assertRaises(ValueError):
            other.tangent(arc, point)
