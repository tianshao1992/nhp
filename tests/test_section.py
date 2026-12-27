"""Matrix-free sections must work at singular fixed-parameter Jacobians."""

import unittest

import numpy as np
from scipy.sparse.linalg import aslinearoperator

from nhp.continuation.section import (
    bordered,
    correct_section,
    locate_section,
    section_events,
    trace_sections,
)


def parabola(z):
    x, p = z
    return np.array([x * x - p]), aslinearoperator(np.array([[2 * x]])), np.array([-1.0])


class SectionTests(unittest.TestCase):
    def test_one_step_can_hold_both_cuts_and_the_fold(self):
        first = correct_section(parabola, [-0.05, 0.0025], [1, -0.1])
        path = list(trace_sections(parabola, first, lambda p: p.state[0] > 0.04, step=0.1))
        self.assertEqual(len(path), 2)
        events = {"turn": lambda p: p.tangent[-1], "cut": lambda p: p.state[-1] - 0.001}
        rows = list(section_events(parabola, path, events))
        self.assertEqual([label for label, _ in rows], ["cut", "turn", "cut"])
        np.testing.assert_allclose(
            [p.state[0] for _, p in rows], [-np.sqrt(0.001), 0, np.sqrt(0.001)], atol=2e-9
        )
        self.assertLess(abs(rows[1][1].tangent[-1]), 1e-10)
        touch = list(section_events(parabola, path, {"touch": lambda p: p.state[-1]}))
        self.assertEqual(len(touch), 1)
        self.assertLess(abs(touch[0][1].state[-1]), 1e-10)
        ends = list(section_events(parabola, path, {"cut": lambda p: p.state[-1] - 0.0025}))
        np.testing.assert_allclose([p.state[0] for _, p in ends], [-0.05, 0.05], atol=2e-9)
        # A shared input node belongs to only one adjacent interval.
        middle = correct_section(parabola, [0, 0], [1, 0])
        hits = list(section_events(parabola, [first, middle, path[1]], events))
        self.assertEqual([name for name, _ in hits], ["cut", "turn", "cut"])

    def test_tangent_jump_does_not_certify_a_fold(self):
        def corner(z):
            x, p = z
            slope = 0.1 if x >= 0 else -0.1
            return np.array([0.1 * abs(x) - p]), np.array([[slope]]), np.array([-1.0])

        first = correct_section(corner, [-0.05, 0.005], [1, -0.1])
        path = list(trace_sections(corner, first, lambda p: p.state[0] > 0.04, step=0.1))
        with self.assertRaisesRegex(ArithmeticError, "event residual"):
            locate_section(corner, *path, lambda p: p.tangent[-1])
        with self.assertRaisesRegex(ArithmeticError, "event residual"):
            list(section_events(corner, path, {"cut": lambda p: p.state[-1] - 0.001}))
        with self.assertRaises(ValueError):
            list(section_events(corner, path, {}, tol=np.nan))

    def test_null_direction_at_a_fold_and_two_distinct_roots(self):
        initial = correct_section(parabola, [-1, 1], [0, -1])
        path = list(trace_sections(parabola, initial, lambda p: p.state[0] > 1, step=0.45))
        events = {"fold": lambda p: p.tangent[-1], "cut": lambda p: p.state[-1] - 0.25}
        rows = list(section_events(parabola, path, events))
        self.assertEqual([k for k, _ in rows], ["cut", "fold", "cut"])
        np.testing.assert_allclose(
            [p.state for _, p in rows], [[-0.5, 0.25], [0, 0], [0.5, 0.25]], atol=2e-9
        )
        np.testing.assert_allclose(rows[1][1].tangent, [1.0, 0.0], atol=1e-9)
        self.assertTrue(all(p.residual <= 1e-10 for p in path))

    def test_invalid_sections_and_unresolved_cut(self):
        for n in ([0, 0], [np.inf, 0], [1]):
            with self.assertRaises(ValueError):
                correct_section(parabola, [1, 1], n)
        with self.assertRaises(ArithmeticError):
            correct_section(parabola, [0, 0], [0, 1])
        with self.assertRaisesRegex(ArithmeticError, "converge"):
            correct_section(parabola, [1, 2], [1, 0], limit=0)
        point = correct_section(parabola, [0, 0], [1, 0])
        with self.assertRaisesRegex(ArithmeticError, "Refine"):
            locate_section(parabola, point, point, lambda p: p.state[0])
        with self.assertRaisesRegex(ArithmeticError, "budget"):
            list(trace_sections(parabola, point, lambda p: False, limit=1))
        with self.assertRaises(ValueError):
            bordered(np.eye(1), np.ones(2), np.ones(1), np.ones(2))

    def test_failed_trial_reduces_step_and_orders_events(self):
        def restricted(z):
            if z[0] > 0.15:
                raise ArithmeticError("Outside regular region")
            return parabola(z)

        point = correct_section(parabola, [0, 0], [1, 0])
        path = list(trace_sections(restricted, point, lambda p: p.state[0] > 0.05, step=0.4))
        self.assertAlmostEqual(path[1].state[0], 0.1)
        cuts = {"late": lambda p: p.state[0] - 0.09, "early": lambda p: p.state[0] - 0.04}
        self.assertEqual(
            [label for label, _ in section_events(restricted, path, cuts)], ["early", "late"]
        )
