"""Independent return mapping for an intermittently open, two-component Jenkins joint."""

import unittest
from math import acos, asin, atan, cos, hypot, pi, tan, tau

import numpy as np

from nhp.analysis import replay_contact
from nhp.analysis.contact_order import _timing
from nhp.analysis.contact_replay import _increments, _resolution
from nhp.forces import Friction


def joint(mu, *, preload=0.0):
    return Friction((0, 1), 1.0, 1.0, preload, mu, integration="event")


def harmonic(shift):
    return np.array([[0.0, 0.0], [1j, -1j]]) * np.exp(-1j * shift)


class ReplayTests(unittest.TestCase):
    def test_two_slip_directions_and_closed_form_work(self):
        # x=-sin(t), y=sin(t). Unloading reaches the other bound at sin(t)=3/5.
        for shift in (0.16, 4.96):
            actual = (
                ("negative", shift),
                ("elastic", shift + pi / 2),
                ("positive", shift + pi - asin(0.6)),
                ("open", shift + pi),
            )
            q = harmonic(shift)
            for offset in (0.0, 0.5):
                raw = replay_contact(joint(0.25), q, samples=128, levels=0, offset=offset)
                result = replay_contact(joint(0.25), q, samples=128, levels=18, offset=offset)
                phase, duration = _timing(actual, result.events)
                self.assertLess(phase, 5e-7)
                self.assertLess(duration, 1e-6)
                self.assertGreater(abs(raw.loss - 0.15), 1e-6)
                self.assertLess(abs(result.loss - 0.15), 1e-10)
                self.assertLess(abs(result.normal_peak - 1.0), 1e-10)
                self.assertEqual(raw.visits, raw.samples)
                self.assertGreater(result.visits, result.samples)
                self.assertEqual(result.levels, 18)

    def test_reentry_uses_only_closed_part_of_first_chord(self):
        # A full step from the previous open sample would create negative
        # slip for one panel even though |T|/muN is always one third.
        q = harmonic(-1.0e-11)
        for depth in (0, 8, 22):
            result = replay_contact(joint(3.0), q, samples=128, levels=depth)
            self.assertEqual([m for m, _ in result.events], ["elastic", "open"])
            self.assertLess(abs(result.loss), 1.0e-12)

    def test_identically_zero_margin_has_no_spurious_slip(self):
        q = harmonic(0.16)
        initial = q.copy()
        for offset in (0.0, 0.5):
            r = replay_contact(joint(1.0), q, samples=128, levels=18, offset=offset)
            self.assertEqual([m for m, _ in r.events], ["elastic", "open"])
            self.assertLess(abs(r.loss), 1.0e-12)
        np.testing.assert_array_equal(q, initial)

    def test_near_tangent_open_grid_can_hide_both_boundaries(self):
        q = np.array([[0.0, -cos(0.001)], [0.0, 1.0]])
        misses = replay_contact(joint(0.3), q, samples=32, offset=0.5, levels=20)
        self.assertEqual(misses.events, (("open", 0.0),))
        self.assertEqual(misses.levels, 0)
        resolved = replay_contact(joint(0.3), q, samples=32, offset=0.5, levels=20, turn_levels=8)
        timing = _timing((("open", 0.001), ("elastic", tau - 0.001)), resolved.events)
        self.assertLess(timing[0], 2.0e-7)
        self.assertLess(timing[1], 2.0e-4)
        self.assertEqual(resolved.loss, misses.loss)
        self.assertGreater(resolved.normal_peak, 4.99e-7)

    def test_short_chord_uses_trigonometric_increment(self):
        # cos(eps) and cos(2 eps) round to one. Their difference is not zero.
        eps = 2.0e-10
        theta = np.array([eps, 2 * eps, 1.0])
        q = np.array([[0.0, 0.0], [1.0, 0.0]])
        x = np.column_stack((np.cos(theta), np.zeros(3)))
        self.assertEqual(x[1, 0] - x[0, 0], 0.0)
        delta = _increments(q, theta, x)
        np.testing.assert_allclose(delta[1, 0], -1.5 * eps**2, rtol=1e-14, atol=0)

    def test_no_cyclic_memory_assumed_when_always_closed(self):
        with self.assertRaisesRegex(ValueError, "open interval"):
            replay_contact(joint(0.3, preload=2.0), harmonic(0.16))
        with self.assertRaisesRegex(ArithmeticError, "budget"):
            replay_contact(joint(0.3), harmonic(0.16), samples=32, max_samples=32)

    def test_inputs_and_phase_resolution(self):
        law = joint(0.25)
        q = harmonic(0.16)
        for kw in (
            dict(offset=-0.1),
            dict(offset=1),
            dict(turn_levels=3, levels=2),
            dict(samples=2),
            dict(levels=True),
            dict(max_samples=0),
        ):
            with self.assertRaisesRegex(ValueError, "budget"):
                replay_contact(law, q, **kw)
        for a in (q[:1], q[:, 0], q + 1j, q * np.nan):
            with self.assertRaisesRegex(ValueError, "finite"):
                replay_contact(law, a)
        with self.assertRaisesRegex(ValueError, "stiffnesses"):
            replay_contact(joint(0.0), q)
        with self.assertRaisesRegex(ValueError, "coupled"):
            replay_contact(Friction((0,), 1.0, 1.0, 0.0, 0.3, a0=0.2), q)
        with self.assertRaisesRegex(ArithmeticError, "phase"):
            _increments(q, np.ones(2), np.ones((2, 2)))

    def test_odd_initial_grid_keeps_top_harmonic_and_real_dc(self):
        q = np.zeros((4, 2), complex)
        q[3] = harmonic(0.16)[1]
        r = replay_contact(joint(0.25), q, samples=45, levels=18, offset=0.5)
        self.assertEqual(len(r.events), 12)
        self.assertLess(abs(r.loss - 3 * 0.15), 1e-10)


class ResolutionTests(unittest.TestCase):
    @staticmethod
    def short_slip(shift):
        # The upper yield margin is -cos(s) - tan(w) sin(s) in the
        # compressed half cycle. Its minimum ends forward slip at s=w.
        w = 63.2 * tau / (128 * 2**22)
        b = 0.5 + tan(w)
        reverse = atan(b + 0.5) + acos(hypot(1, b - 0.5) / hypot(1, b + 0.5))
        q = np.array([[0.0, 0.0], [1 - 1j * b, -1j]]) * np.exp(-1j * shift)
        return q, (
            ("positive", shift),
            ("elastic", shift + w),
            ("negative", shift + reverse),
            ("open", shift + pi),
        )

    def test_four_apparently_stationary_histories_can_all_fail(self):
        q, truth = self.short_slip(0.16)
        prev = None
        for depth in range(19, 23):
            r = replay_contact(joint(0.5), q, samples=128, levels=depth, offset=0.5, turn_levels=6)
            phase, duration = _timing(truth, r.events)
            self.assertLess(phase, 1e-6)
            self.assertAlmostEqual(duration, 0.0125, places=7)
            self.assertGreater(r.relative_span, 0.001)
            if prev:
                self.assertLess(_timing(prev, r.events)[1], 1e-7)
            prev = r.events

    def test_refine_until_short_interval_resolved_without_event_reference(self):
        for shift in (0.16, 4.96):
            q, truth = self.short_slip(shift)
            r = replay_contact(
                joint(0.5), q, samples=128, levels=22, turn_levels=6, resolution=(1e-6, 0.001)
            )
            self.assertGreater(r.levels, 22)
            self.assertLess(r.levels, 30)
            self.assertLessEqual(r.phase_span, 1e-6)
            self.assertLessEqual(r.relative_span, 0.001)
            phase, duration = _timing(truth, r.events)
            self.assertLess(phase, 1e-6)
            self.assertLess(duration, 0.001)

    def test_resolution_keeps_base_depth_and_rejects_insufficient_budget(self):
        settings = dict(samples=128, levels=22, turn_levels=6, resolution=(1e-6, 0.001))
        simple = replay_contact(joint(0.25), harmonic(0.16), **settings)
        self.assertEqual(simple.levels, settings["levels"])
        q, _ = self.short_slip(0.16)
        with self.assertRaisesRegex(ArithmeticError, "resolution"):
            replay_contact(joint(0.5), q, extra_levels=2, **settings)
        with self.assertRaisesRegex(ArithmeticError, "resolution"):
            replay_contact(joint(0.5, preload=-3.0), q, **settings)

    def test_nonuniform_reversal_uses_both_chords_across_seam(self):
        phase = np.array([0.1, 0.6, 2.0, 4.0, tau - 0.1])
        mode = np.array([1, 1, 0, 2, 2])
        span, relative = _resolution(phase, mode, np.array([0, 2, 3]))
        # The chord before reversion to stick is much larger than the
        # chord carrying the new mode. Include its full width at phase zero.
        self.assertAlmostEqual(span, tau - 4.0 + 0.1)
        self.assertAlmostEqual(relative, (span + 1.4) / 1.9)

    def test_bad_resolution(self):
        q = harmonic(0.16)
        for pair in ((0, 0.1), (-1, 0.1), (1, 1), (0.1,), (np.nan, 0.5), (True, 0.1), (1, "a")):
            with self.assertRaisesRegex(ValueError, "resolution"):
                replay_contact(joint(0.3), q, resolution=pair)
        for extra in (False, -1, 0.1):
            with self.assertRaisesRegex(ValueError, "budget"):
                replay_contact(joint(0.3), q, extra_levels=extra)
