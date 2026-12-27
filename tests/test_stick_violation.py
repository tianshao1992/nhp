"""Independent checks of the two-phase, full-stick exclusion test."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from nhp.forces.jenkins import Law, project, stick_violation
from nhp.harmonic.jenkins import refine_jenkins, solve_jenkins


class StickViolationTests(unittest.TestCase):
    def test_confirmation_count_resets_after_a_false_plateau(self):
        free = np.array([[0.0, 0.0, 0.0], [0.0, -1j, 0.0]])
        g = np.zeros((2, 3, 3))
        law = Law(1, 1, 1, 0.5)
        base = solve_jenkins(g, free, [1], law)
        changed = replace(base, reaction=base.reaction * 1.01)
        with patch(
            "nhp.harmonic.jenkins.solve_jenkins",
            side_effect=[base, base, changed, changed, changed],
        ):
            history = refine_jenkins(g, free, [1], law, max_samples=1024)
        self.assertEqual([step.agreements for step in history], [0, 1, 0, 1, 2])
        self.assertTrue(history[-1].passed)

    def test_last_interval_slip_before_lift_off(self):
        free = np.zeros((2, 3), complex)
        free[1] = [300, -1j, 0]
        checks = refine_jenkins(np.zeros((2, 3, 3)), free, [1], Law(1, 1, 0, 0.3), max_samples=1024)
        for check in checks[:2]:
            self.assertFalse(check.orbit.slipped[0])
            self.assertAlmostEqual(check.orbit.opened[0], 0.5)
            self.assertGreater(check.violation, 0.99)
            self.assertFalse(check.passed)
        self.assertTrue(checks[2].orbit.slipped[0])
        self.assertFalse(checks[2].passed)
        self.assertEqual(checks[3].agreements, 1)
        self.assertFalse(checks[3].passed)
        self.assertTrue(checks[4].passed)

    def test_64_steps_miss_the_peak_between_samples(self):
        q = np.zeros((1, 3, 7))
        angle = np.pi / 64
        q[0, 1, 1:3] = 1.0006 * np.array([np.cos(angle), np.sin(angle)])
        law = Law(1, 1, 1, 1, samples=64)
        self.assertFalse(project(q, law)[2][0])
        self.assertTrue(project(q, replace(law, samples=128))[2][0])
        self.assertAlmostEqual(stick_violation(q, law)[0], 0.0006, places=12)

    def test_constant_offset_and_normal_variation(self):
        law = Law(2, 3, 1.5, 0.5)
        q = np.zeros((3, 3, 3))
        q[:, 0] = [0.5, 0.4, -0.2]
        q[:, 1, 1], q[:, 2, 2] = [0.5, 1, 1.4], 0.3
        # DC preload plus mean normal force gives a mean radius of 1 N.
        bound = stick_violation(q, law)
        np.testing.assert_allclose(bound, [0, 0, 0.4], atol=1e-12)
        q[:, 1:, 0] = [1e15, -1e15]
        np.testing.assert_array_equal(stick_violation(q, law), bound)

    def test_even_and_mixed_harmonics_use_the_whole_motion(self):
        q = np.zeros((3, 3, 7))
        q[0, 1, 3:5] = [1.0, 0.75]
        # Sum of cos θ and cos 3θ at θ=0, where the normal radius is 0.9 N.
        q[1, 0, 3] = -0.1
        q[1, 1, [1, 5]] = [0.8, 0.4]
        # cos θ − 0.2 cos 3θ has maximum below 1. A test of cos θ alone fails.
        q[2, 1, [1, 5]] = [1.05, -0.21]
        np.testing.assert_allclose(stick_violation(q, Law(1, 1, 1, 1)), [0.25, 0.3, 0], atol=1e-12)

    def test_grid_catches_violations_away_from_dominant_axis(self):
        # At θ=0 the two terms cancel almost completely. At π/4 they add.
        q = np.zeros((1, 3, 7))
        q[0, 1, [1, 5]] = [0.8, -0.7]
        bound = stick_violation(q, Law(1, 1, 1, 1))[0]
        self.assertGreaterEqual(bound, 1.5 / np.sqrt(2) - 1 - 1e-12)

    def test_degenerate_and_invalid_inputs(self):
        law = Law(1, 1, 1, 0)
        self.assertEqual(stick_violation(np.zeros((0, 3, 3)), law).shape, (0,))
        np.testing.assert_array_equal(stick_violation(np.ones((2, 3, 1)), law), [0, 0])
        q = np.zeros((1, 3, 3))
        q[0, 1, 1] = 1
        self.assertAlmostEqual(stick_violation(q, law)[0], 1.0)
        q[0, 0, 0] = -2
        self.assertAlmostEqual(stick_violation(q, replace(law, mu=1))[0], 1.0)
        for bad in (q[0], q[:, :2], q[..., :2], q * np.nan, np.zeros((1, 3, 65))):
            with self.assertRaises(ValueError):
                stick_violation(bad, law)

    def test_refinement_does_not_accept_a_contradiction_or_a_lone_grid(self):
        g = np.zeros((2, 3, 3))
        free = np.zeros((2, 3), complex)
        free[1, 1] = 1.0001 * np.exp(-1j * np.pi / 128)
        law = Law(1, 1, 1, 1, 64)
        history = refine_jenkins(g, free, [1], law, max_samples=128)
        self.assertFalse(history[-1].passed)
        self.assertTrue(all(c.violation > 0 for c in history))
        history = refine_jenkins(g, free, [1], law, max_samples=512, confirmations=1)
        self.assertTrue(history[-1].passed)
        self.assertEqual(history[-1].law.samples, 512)
        self.assertTrue(history[-1].orbit.slipped[0])
        free_slip = refine_jenkins(g, free, [1], Law(1, 1, 1, 0, 64), max_samples=256)
        self.assertTrue(free_slip[-1].passed)
        np.testing.assert_allclose(free_slip[-1].orbit.work, 0.0)
        with self.assertRaises(ValueError):
            refine_jenkins(g, free, [1], law, max_samples=32)
        with self.assertRaises(ValueError):
            refine_jenkins(g, free, [1], law, max_samples=256, confirmations=0)
        for kw in (dict(mix=0.0), dict(initial=free), dict(initial=np.ones((2, 1, 3)) * 1j)):
            with self.assertRaises(ValueError):
                solve_jenkins(g, free, [1], law, **kw)
        with self.assertRaises(ValueError):
            solve_jenkins(g, free + 1j, [1], law)
        with self.assertRaises(ValueError):
            solve_jenkins(g[:1], free, [1], law)
