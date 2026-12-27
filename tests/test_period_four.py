"""The two 2T flips launch genuine four-period motions."""

import unittest
from dataclasses import replace
from importlib import import_module

import numpy as np

from nhp.continuation.section import trace_sections

period = import_module("papers.2003_friction_interface.period_four")


class FourPeriodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shot = period.Shooting(extrema=True)
        cls.eq = period.FourPeriod(shot)
        cls.low, cls.high = period.parent_flips(shot)
        cls.first = cls.eq.start(cls.low, 0.02)

    def test_phase_equivalence_and_rejection_of_shorter_periods(self):
        p = self.first
        x = p.state[:-1].reshape(4, -1)
        reference = self.eq.measure(p, check=True)
        self.assertGreater(reference["quarter_um"], 0.002)
        self.assertLess(reference["flow_error"], 1e-8)
        for j in (1, 2, 3):
            q = replace(p, state=np.r_[np.roll(x, j, axis=0).ravel(), p.state[-1]])
            self.assertEqual(period.phase_distance(p, q), 0.0)
            other = self.eq.measure(q)
            for key in ("radius", "quarter_um", "half_um", "drive_um"):
                self.assertAlmostEqual(reference[key], other[key], delta=1e-9)
        for size in (1, 2):
            y = np.tile(x[:size], (4 // size, 1))
            with self.assertRaisesRegex(ArithmeticError, "Repeated"):
                self.eq.measure(replace(p, state=np.r_[y.ravel(), p.state[-1]]))

    def test_four_block_tangent_and_too_large_a_launch(self):
        z = self.first.state
        direction = np.linspace(-1.0, 1.0, len(z))
        h = direction * 1e-6
        r, J, column = self.eq.linearize(z)
        fd = (self.eq.linearize(z + h)[0] - self.eq.linearize(z - h)[0]) / 2e-6
        self.assertLess(np.max(abs(r)), 1e-9)
        np.testing.assert_allclose(
            J @ direction[:-1] + column * direction[-1], fd, atol=1e-7, rtol=0
        )
        small = self.eq.measure(self.eq.start(self.high, 0.001), check=True)
        large = self.eq.measure(self.eq.start(self.high, 0.005), check=True)
        self.assertGreater(small["diff_2T_um"], 0.0009)
        self.assertLess(small["radius"], 0.92)
        self.assertGreater(large["radius"], 1.3)
        self.assertGreater(small["kn"], large["kn"])

    def test_stable_patch_between_two_unstable_sections(self):
        path = list(
            trace_sections(
                self.eq.linearize, self.first, lambda p: p.state[-1] >= np.log(12), step=0.05
            )
        )
        events = list(period.stiffness_events(self.eq.linearize, path, [11.75, 11.865, 12]))
        rows = [self.eq.measure(p, check=True) for _, p in events]
        self.assertEqual([r["radius"] < 1 for r in rows], [False, True, False])
        self.assertAlmostEqual(rows[1]["radius"], 0.71454, delta=1e-5)
        self.assertLess(max(r["replay_um"] for r in rows), 1e-7)

        # Very small HB residuals can hide a shorter period or the wrong stability sign.
        point = events[0][1]
        with self.assertRaises(ValueError):
            period.harmonic_check(self.eq, point, 3)
        repeated, coarse, fine = [period.harmonic_check(self.eq, point, h) for h in (12, 28, 60)]
        self.assertEqual(repeated["status"], "repeated")
        self.assertIsNone(repeated["estimated_radius"])
        self.assertLess(max(r["residual_um"] for r in (repeated, coarse, fine)), 1e-9)
        self.assertEqual([coarse["switches"], fine["switches"]], [16, 18])
        self.assertLess(coarse["estimated_radius"], 1)
        self.assertGreater(fine["estimated_radius"], 1)
        self.assertAlmostEqual(fine["estimated_radius"], rows[0]["radius"], delta=0.04)
