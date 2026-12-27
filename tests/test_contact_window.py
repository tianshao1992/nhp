"""A local peak screen must keep ambiguous and failed cases visible."""

import csv
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from research.sparse_solvers.contact_branch import CASES, Point
from research.sparse_solvers.contact_window import Level, classify, screen


def levels(*maxima):
    return [Level(191 + 32 * i, k, ("open", "positive")) for i, k in enumerate(maxima)]


class WindowTests(unittest.TestCase):
    def test_empirical_band_requires_three_consistent_peaks(self):
        group = levels(1.1, 1.2, 1.1)
        side, lo, hi = classify(group, 1.15)
        self.assertEqual(side, "unresolved")
        self.assertLess(lo, 1.1)
        self.assertGreater(hi, 1.2)
        self.assertEqual(classify(group, hi)[0], "unresolved")
        self.assertEqual(classify(group, lo)[0], "unresolved")
        self.assertEqual(classify(group, 1.4)[0], "above")
        self.assertEqual(classify(group, 0.9)[0], "below")
        group[0] = replace(group[0], modes=("positive", "open"))
        self.assertEqual(classify(group, 0.9)[0], "below")
        for change in (dict(order=159), dict(modes=("open", "negative")), dict(maximum=np.nan)):
            modified = [replace(group[0], **change), *group[1:]]
            self.assertEqual(classify(modified, 0.9)[0], "unresolved")

    def test_a_later_change_of_side_is_not_erased(self):
        # Three consistent peaks do not imply a bound on the next one.
        history = levels(0.95, 0.95, 0.95, 1.1, 1.1, 1.1)
        decisions = [classify(history[:i], 1.0)[0] for i in range(1, 7)]
        self.assertEqual(
            decisions, ["unresolved", "unresolved", "above", "unresolved", "unresolved", "below"]
        )
        self.assertEqual(classify(levels(1.0, 1.0, 1.0), 1.0 + 1e-10)[0], "unresolved")
        self.assertEqual(classify(levels(1.2, 0.9, 1.2), 1.0)[0], "unresolved")

    def test_failed_transfer_reports_all_fixed_targets(self):
        tip = Point(1.0, np.zeros((2, 2)), 0.0, 0.0, "max")
        case = replace(CASES[31], order=95)
        fine = replace(case, order=159)

        def broken(*args):
            yield fine, [tip]
            raise ArithmeticError("anchor failed")

        module = "research.sparse_solvers.contact_window."
        with (
            TemporaryDirectory() as tmp,
            patch(module + "locate", return_value=([(fine, [tip])], fine, tip, [0.91])),
            patch(module + "transfer_arcs", broken),
            patch(module + "describe", return_value=dict(modes="open positive")),
            patch(module + "correct", return_value=SimpleNamespace(field_residual=1e-12)),
        ):
            with self.assertRaisesRegex(ArithmeticError, "anchor failed"):
                screen(Path(tmp), case, targets=(0.98, 1.05))
            with (Path(tmp) / "screen.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["k"] for r in rows], ["0.98", "1.05"] * 2)
            self.assertTrue(all(r["side"] == "unresolved" for r in rows))
            self.assertTrue(all(r["error"] == "anchor failed" for r in rows[2:]))
