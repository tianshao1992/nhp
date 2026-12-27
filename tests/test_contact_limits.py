"""A failed trace and a missing root pair are different observations."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from research.sparse_solvers.contact_branch import Point
from research.sparse_solvers.contact_limits import bracket, compare_arcs


def peak_arc(sign):
    return [
        Point(1, np.array([-sign]), 1, 0),
        Point(2, np.array([0]), 0, 0, turn="max"),
        Point(0.9, np.array([1.1 * sign]), -1, 0),
    ]


class LocalFoldTests(unittest.TestCase):
    def test_never_count_an_incomplete_or_reversing_flank(self):
        left, peak, right = peak_arc(1)
        for arc in (
            [left, peak],
            [left, peak, replace(right, k=1.02)],
            [left, peak, replace(right, slope=1)],
            [left, replace(peak, slope=0.1), right],
            [left, peak, right, peak, right],
        ):
            with self.assertRaises(ArithmeticError):
                bracket(arc, 1)

    def test_compare_both_directions_before_reporting_zero(self):
        def roots(solver, case, arc, k):
            if k > 2:
                return []
            return [
                SimpleNamespace(displacement=s * arc[0].d, field_residual=1e-13) for s in (1, -1)
            ]

        left, right = peak_arc(1), peak_arc(-1)
        with patch("research.sparse_solvers.contact_limits.intersections", roots):
            rows = compare_arcs(None, None, [left, right], [1, 2.01])
            self.assertEqual([r["count"] for r in rows], [2, 0])
            self.assertEqual(rows[0]["mismatch"], 0)
            self.assertIsNone(rows[1]["field"])
            with self.assertRaisesRegex(ArithmeticError, "close"):
                compare_arcs(None, None, [left, right], [1, 2.0])
            with self.assertRaisesRegex(ArithmeticError, "same roots"):
                compare_arcs(None, None, [left, left], [1, 2.01])
            right[1] = replace(right[1], k=2.1)
            with self.assertRaisesRegex(ArithmeticError, "maxima"):
                compare_arcs(None, None, [left, right], [1, 2.2])
