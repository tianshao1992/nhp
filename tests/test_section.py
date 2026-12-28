"""Matrix-free sections must work at singular fixed-parameter Jacobians."""

import unittest

import numpy as np
from scipy.sparse.linalg import aslinearoperator

from nhp.continuation.section import (
    bordered,
    correct_section,
    first_return,
    locate_section,
    section_events,
    split_sections,
    trace_sections,
)


def parabola(z):
    x, p = z
    return np.array([x * x - p]), aslinearoperator(np.array([[2 * x]])), np.array([-1.0])


class SectionTests(unittest.TestCase):
    def test_switch_inside_a_step_reveals_two_turns_and_three_roots(self):
        # End tangents agree even though p=x^3-0.03x turns at x=±0.1.
        def cubic(z):
            x, p = z
            return np.array([x**3 - 0.03 * x - p]), np.array([[3 * x * x - 0.03]]), np.array([-1.0])

        points = [correct_section(cubic, [x, 0], [1, 0]) for x in (-0.3, 0.3)]
        events = {"fold": lambda p: p.tangent[-1], "cut": lambda p: p.state[-1]}
        self.assertEqual(len(list(section_events(cubic, points, events))), 1)

        def margins(p):
            x = p.state[0]
            return [x - 0.2, x, -2 * x, x + 0.3]

        path = split_sections(cubic, points, margins)
        np.testing.assert_allclose([p.state[0] for p in path], [-0.3, 0, 0.2, 0.3], atol=1e-10)
        rows = list(section_events(cubic, path, events))
        self.assertEqual([k for k, _ in rows], ["cut", "fold", "cut", "fold", "cut"])
        a = np.sqrt(0.03)
        np.testing.assert_allclose([p.state[0] for _, p in rows], [-a, -0.1, 0, 0.1, a], atol=1e-9)
        with self.assertRaises(ArithmeticError):
            split_sections(cubic, points, lambda p: [np.nan])
        with self.assertRaises(ValueError):
            split_sections(cubic, points, lambda p: [0] if p.state[0] < 0 else [0, 1])

    def test_loose_event_tolerance_keeps_equilibrium_accurate(self):
        path = [correct_section(parabola, [x, x * x], [1, 0]) for x in (-1e-4, 1e-4)]
        hit = locate_section(parabola, *path, lambda p: p.state[0], tol=1e-7)
        self.assertLess(hit.residual, 1e-10)
        self.assertAlmostEqual(hit.state[-1], 0, places=12)

    def test_closure_requires_same_state_and_orientation(self):
        def circle(z):
            x, y = z
            return np.array([x * x + y * y - 1]), np.array([[2 * x]]), np.array([2 * y])

        def point(angle):
            x, y = np.cos(angle), np.sin(angle)
            return correct_section(circle, [x, y], [-y, x])

        start, left, right = point(0), point(-0.1), point(0.05)
        hit = first_return(circle, start, left, right, radius=0.2)
        np.testing.assert_allclose(hit.state, start.state, atol=1e-10)
        self.assertIsNone(first_return(circle, start, right, left, radius=0.2))
        self.assertIsNone(first_return(circle, start, start, right, radius=0.2))
        self.assertIsNone(first_return(circle, start, left, right, radius=0.01))
        # A second root on the same plane is not a return even with the same orientation.
        other = correct_section(circle, [-1, 0], [0, 1])
        self.assertIsNone(first_return(circle, start, left, other, radius=3.0))
        with self.assertRaises(ValueError):
            first_return(circle, start, left, right, radius=0.0)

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
