"""Control flow of the optional high-order reproduction. No external field files."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from research.mistuning import impeller_h97 as experiment


def point(k, direction):
    return SimpleNamespace(ky=k, tangent=np.array([float(direction)]))


class ReplayTests(unittest.TestCase):
    def test_rejected_steps_never_advance_the_seed(self):
        arc = Mock()
        arc.advance.side_effect = ArithmeticError("reject")
        seed = point(1.78e6, -1)
        with redirect_stdout(StringIO()) as log, self.assertRaisesRegex(ArithmeticError, "reject"):
            list(experiment._trace(arc, seed))
        self.assertIn("rejected step", log.getvalue())
        self.assertTrue(all(c.args[0] is seed for c in arc.advance.call_args_list))
        self.assertLess(arc.advance.call_args.args[1], 2e-7)

    def test_wrong_return_branch_aborts_before_counting_targets(self):
        arc = Mock()
        arc.advance.return_value = point(1.58e6, 1)
        with patch.object(experiment, "_report", return_value=[None] * 21):
            with self.assertRaisesRegex(ArithmeticError, "return branch"):
                list(experiment._trace(arc, point(1.78e6, -1)))
        arc.intersect.assert_not_called()

    def test_only_four_recomputed_sections_are_returned(self):
        arc = Mock()
        arc.advance.side_effect = [point(k, 1) for k in (1.584e6, 2.2e6, 2.83e6, 3.8e6, 5.1e6)]
        arc.intersect.side_effect = lambda left, right, k: point(k, 1)
        with (
            patch.object(experiment, "_report", return_value=[None] * 23),
            patch.object(experiment, "_predict"),
            patch.object(
                experiment, "_correct", side_effect=lambda arc, k, guess, sign: point(k, sign)
            ),
        ):
            hits = list(experiment._trace(arc, point(1.78e6, -1)))
        np.testing.assert_array_equal([p.ky for p in hits], 5 * np.logspace(0, 6, 49)[45:])
        self.assertEqual(arc.intersect.call_count, 4)

    def test_failed_section_is_not_silently_replaced_by_a_step(self):
        arc = Mock()
        arc.advance.side_effect = [point(k, 1) for k in (1.584e6, 2.2e6)]
        arc.intersect.side_effect = ArithmeticError("fixed failure")
        with patch.object(experiment, "_report", return_value=[None] * 23):
            with self.assertRaisesRegex(ArithmeticError, "fixed failure"):
                next(experiment._trace(arc, point(1.78e6, -1)))

    def test_event_times_are_periodic_and_must_return_to_stick(self):
        sequence = [("open", 3.0 + 0.01 * j) for j in range(17)]
        start = 1.9809 + 2 * np.pi
        slip = sequence + [("negative", start), ("elastic", start + 0.00016)]
        self.assertTrue(experiment._short_slip(slip))
        self.assertTrue(experiment._short_slip([(mode, t - 2 * np.pi) for mode, t in slip]))
        self.assertFalse(experiment._short_slip(slip[:-1] + [("open", start + 0.00016)]))
        self.assertFalse(experiment._short_slip(slip[:-1] + [("elastic", start + 0.005)]))
        self.assertFalse(experiment._short_slip(slip[1:]))


class FullFieldTests(unittest.TestCase):
    def setUp(self):
        self.points = [
            SimpleNamespace(ky=k, solution=(np.zeros((98, 2)), None, None))
            for k in 5 * np.logspace(0, 6, 49)[45:]
        ]

    def test_every_section_replays_a_fresh_complete_sequence(self):
        read = []

        def load(folder, hz, h, *, full):
            self.assertTrue(full)
            self.assertEqual(hz, 2963.0)
            read.append(h)
            return h

        def check(part, rows, ports, law, solution, fields):
            self.assertEqual(list(fields), list(range(98)))
            return (0.0,) * 7

        with (
            patch.object(experiment.joint, "structure", return_value=(None, None)) as build,
            patch.object(experiment, "StiffnessArc") as arc,
            patch.object(experiment.joint, "field", side_effect=load),
            patch.object(experiment.joint, "verify", side_effect=check),
            redirect_stdout(StringIO()) as log,
        ):
            experiment.verify_sections(None, None, self.points, "scipy")
        build.assert_called_once_with("scipy")
        self.assertEqual(
            [c.args[0] for c in arc.return_value._law.call_args_list], [p.ky for p in self.points]
        )
        self.assertEqual(read, list(range(98)) * 4)
        self.assertEqual(log.getvalue().count("verified "), 4)

    def test_partial_or_wrong_order_never_reaches_reassembly(self):
        with patch.object(experiment.joint, "structure") as build:
            for points in (self.points[1:], self.points[::-1], [self.points[0]] * 4):
                with self.assertRaisesRegex(ValueError, "exact H97"):
                    experiment.verify_sections(None, None, points, "scipy")
            self.points[1].solution = (np.zeros((97, 2)), None, None)
            with self.assertRaises(ValueError):
                experiment.verify_sections(None, None, self.points, "scipy")
            build.assert_not_called()

    def test_force_failure_propagates_before_verified_print(self):
        with (
            patch.object(experiment.joint, "structure", return_value=(None, None)),
            patch.object(experiment, "StiffnessArc"),
            patch.object(experiment.joint, "verify", side_effect=ArithmeticError("bad force")),
            redirect_stdout(StringIO()) as log,
            self.assertRaisesRegex(ArithmeticError, "bad force"),
        ):
            experiment.verify_sections(None, None, self.points, "scipy")
        self.assertNotIn("verified ", log.getvalue())
