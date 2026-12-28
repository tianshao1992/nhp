"""High-order event bracketing with and without resolved Fourier extrema."""

import unittest
from math import pi, tau
from unittest.mock import patch

import numpy as np

from nhp.forces import events


def shifted_cosine(h, width):
    q = np.zeros((h + 1, 2))
    q[0, 0] = -np.cos(width)
    q[h] = [np.cos(pi / 4), np.sin(pi / 4)]
    return q


class BracketTests(unittest.TestCase):
    def test_moderate_order_uses_bounds_but_reverts_at_grazing(self):
        for h in (12, 15, 31, 47):
            q = shifted_cosine(h, 0.11)
            with patch.object(events, "_bounded_cuts", return_value=None):
                ref, _ = events.closed_windows(q)
            with patch.object(np, "roots", side_effect=AssertionError("unexpected fallback")):
                actual, _ = events.closed_windows(q)
            np.testing.assert_allclose(actual, ref, rtol=0, atol=1e-12)
            q = shifted_cosine(h, 0.0)
            with patch.object(np, "roots", wraps=np.roots) as roots:
                events.find_crossings(q)
                roots.assert_called_once()

    def test_a_single_thin_pulse_needs_only_local_bisection(self):
        center, width = 3.0307, 1e-5
        q = np.zeros((129, 2))
        q[0, 0] = -np.cos(width)
        q[1] = [np.cos(center), np.sin(center)]
        with patch.object(np, "roots", side_effect=AssertionError("unexpected fallback")):
            windows, whole = events.closed_windows(q)
        self.assertFalse(whole)
        np.testing.assert_allclose(windows, [[center - width, center + width]], rtol=0, atol=5e-11)

    def test_no_grid_sample_in_contact_but_all_windows_resolved(self):
        h, width = 64, 0.03
        q = shifted_cosine(h, width)
        grid = np.arange(4 * h) * tau / (4 * h)
        self.assertTrue(np.all(np.cos(h * grid - pi / 4) + q[0, 0] < 0))
        with patch.object(np, "roots", side_effect=AssertionError("unexpected fallback")):
            windows, whole = events.closed_windows(q)
        self.assertFalse(whole)
        center = (pi / 4 + tau * np.arange(h)) / h
        expected = center[:, None] + np.array([-width, width]) / h
        np.testing.assert_allclose(windows, expected, rtol=0, atol=2e-14)

    def test_grazing_zero_and_unresolved_thin_windows_revert_to_stationary_points(self):
        for width in (0.0, 1e-4):
            q = shifted_cosine(64, width)
            self.assertIsNone(events._bounded_cuts(q, np.arange(1, 65)))
        with patch.object(np, "roots", wraps=np.roots) as roots:
            windows, whole = events.closed_windows(q)
            roots.assert_called_once()
        self.assertFalse(whole)
        self.assertEqual(len(windows), 64)
        np.testing.assert_allclose(np.diff(windows), 2e-4 / 64, rtol=1e-5)

    def test_signs_and_rates_match_polynomial_brackets(self):
        rng = np.random.default_rng(832)
        h = 67
        for power in (0, 1, 2):
            q = rng.normal(size=(h + 1, 2)) / np.arange(1, h + 2)[:, None] ** power
            q[0] = [0.0, 0.0]
            for rate in (False, True):
                with patch.object(events, "_bounded_cuts", return_value=None):
                    ref, moving, _ = events.find_crossings(q, slip_rate=rate)
                    expected, whole = events.closed_windows(q)
                with patch.object(np, "roots", side_effect=AssertionError("unexpected fallback")):
                    actual, mask, _ = events.find_crossings(q, slip_rate=rate)
                    windows, continuous = events.closed_windows(q)
                self.assertEqual(continuous, whole)
                np.testing.assert_allclose(actual[mask], ref[moving], rtol=0, atol=2e-13)
                np.testing.assert_allclose(windows, expected, rtol=0, atol=2e-13)

    def test_period_cut_and_uninterrupted_sign(self):
        q = np.zeros((65, 2))
        q[1, 1] = 1.0
        self.assertIsNone(events._bounded_cuts(q, np.arange(1, 65)))
        windows, _ = events.closed_windows(q)
        np.testing.assert_allclose(windows, [(0, pi)], atol=1e-14)
        q[0, 0] = 2
        for sign in (1, -1):
            phases, moving, closed = events.find_crossings(sign * q)
            np.testing.assert_array_equal(phases, [0, tau])
            self.assertFalse(moving.any())
            self.assertEqual(bool(closed[0]), sign > 0)
