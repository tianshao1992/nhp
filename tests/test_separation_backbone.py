"""Petrov GT2006-90147 Fig. 4. Check peak definitions, corner and missing branches."""

import csv
import unittest
from importlib import import_module

from examples.peak_support import damper, waveform

friction = import_module("examples.2006_direct_resonance.friction")
separation = import_module("examples.2006_direct_resonance.separation")


class SeparationBackbone(unittest.TestCase):
    def test_waveform_and_harmonic_peaks_are_distinct(self):
        a, q = separation.correct_peak(100, 1, "max_x", 7.0)
        b, r = separation.correct_peak(100, 1, "harmonic", 6.94)
        self.assertAlmostEqual(a["omega"], 7.01332319, places=6)
        self.assertAlmostEqual(b["omega"], 6.94497160, places=6)
        self.assertGreater(a["amplitude"], waveform(damper(loss=True, variation=320), r))
        self.assertGreater(b["amplitude"], float(q[0, 2:4].norm()))
        for peak in (a, b):
            self.assertEqual(peak["kind"], "stationary")
            self.assertLess(peak["residual"], 1e-8)

    def test_second_harmonic_corner_is_not_a_stationary_root(self):
        peak, _ = separation.correct_peak(400, 2, "harmonic", 3.45)
        self.assertEqual(peak["kind"], "corner")
        self.assertAlmostEqual(peak["omega"], 3.44972466, places=6)
        self.assertGreater(peak["left_slope"], 0)
        self.assertLess(peak["right_slope"], 0)

    def test_corner_matches_onset_of_reverse_slip(self):
        p = separation.problem(400)
        search = separation.search(2, "harmonic")
        onset = friction.slip_onset(p)
        peak = search.solve(p, 3.45)
        self.assertAlmostEqual(onset, peak.frequency, places=8)
        # One-sided differences of A²/2 independently verify the response slopes.
        for sign in (-1, 1):
            h = sign * 1e-7
            side = search.sample(p, peak.frequency + h, coefficients=peak.coefficients)
            self.assertLess(sign * friction.slip_margin(side.coefficients), 0)
            slope = (side.amplitude**2 - peak.amplitude**2) / (2 * h)
            self.assertAlmostEqual(slope / side.slope, 1, delta=0.002)

    def test_refine_steep_locus_but_break_on_unresolved_jump(self):
        trace = separation.search(2, "harmonic").trace
        a, b = trace(separation.problem, [169, 170], 3.937, max_jump=0.065)
        self.assertGreater(abs(b.peak.frequency - a.peak.frequency), 0.065)
        self.assertEqual(b.status, "refined")
        self.assertEqual(a.segment, b.segment)
        a, b = trace(separation.problem, [180, 181], 3.698, max_jump=0.065)
        self.assertEqual(b.status, "jump")
        self.assertNotEqual(a.segment, b.segment)

    def test_tracking_log_accounts_for_missing_peaks(self):
        with (separation.OUTPUT / "fig4_tracking.csv").open(encoding="utf8", newline="") as f:
            log = list(csv.DictReader(f))
        with (separation.OUTPUT / "fig4_backbone.csv").open(encoding="utf8", newline="") as f:
            peaks = list(csv.DictReader(f))

        def key(r):
            return r["observable"], r["order"], r["drive"], r["segment"]

        self.assertEqual([key(r) for r in log if r["segment"]], [key(r) for r in peaks])
        missing = [r for r in log if not r["segment"]]
        self.assertEqual(len(missing), 22)
        self.assertTrue(all(r["status"] == "no_peak" and r["restarted"] == "True" for r in missing))

    def test_locus_respects_sides_and_breaks(self):
        with (separation.OUTPUT / "fig4_backbone.csv").open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for r in rows:
            self.assertGreater(
                float(r["amplitude"]),
                max(float(r[key]) for key in ("left_amplitude", "right_amplitude")),
            )
            self.assertGreater(float(r["left_slope"]), 0)
            self.assertLess(float(r["right_slope"]), 0)
            self.assertLess(float(r["residual"]), 1e-8)
        for obs in ("max_x", "harmonic"):
            for order in (1, 2, 3):
                path = [r for r in rows if r["observable"] == obs and int(r["order"]) == order]
                self.assertTrue(set(separation.DRIVES).issubset(float(r["drive"]) for r in path))
                for a, b in zip(path, path[1:]):
                    step = float(b["drive"]) - float(a["drive"])
                    self.assertGreater(step, 0)
                    if step > 5:
                        self.assertNotEqual(a["segment"], b["segment"])
