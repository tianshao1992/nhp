"""Check the wide search on short, independently initialized frequency intervals."""

import unittest
from dataclasses import replace
from math import sqrt
from unittest.mock import patch

import numpy as np

from demo.contact_peaks import build, correct, find_peaks, peak_info, sweep
from demo.contact_wide import WINDOW, compare, grazing_preload
from nhp import PeakSearch
from nhp.analysis.peak_search import PeakNotFound


def interval(problem, lo, hi, arc=0.065):
    steps = replace(sweep(lo, hi), arc_len=arc).steps(problem)
    return [(float(w), q, info.residual_norm) for w, q, info in steps]


class WidePeaks(unittest.TestCase):
    def test_different_stability_on_neighbouring_peaks(self):
        model = build(mu=0.02)
        path = interval(model, 10.1, 10.55)
        rows = [r for r, _ in find_peaks(model, path, window=WINDOW) if r["dof"] == "x"]
        self.assertEqual(len(rows), 2)
        first, second = rows
        self.assertAlmostEqual(first["omega_rad_s"], 10.28039859, places=7)
        self.assertAlmostEqual(second["omega_rad_s"], 10.35113445, places=7)
        self.assertGreater(first["A1x"], second["A1x"])
        self.assertGreater(first["growth"], 0)
        self.assertLess(second["growth"], 0)

    def test_two_open_windows_at_low_preload(self):
        model = build(n0=10)
        path = interval(model, 4.90, 5.08, arc=0.02)
        ((row, seed),) = [
            (r, p) for r, p in find_peaks(model, path, window=WINDOW) if r["dof"] == "x"
        ]
        self.assertEqual(row["windows"], 2)
        self.assertAlmostEqual(row["omega_rad_s"], 4.99792723, places=7)
        self.assertGreater(row["A2y"] / row["A1y"], 0.9)
        high = build(n0=10, harmonics=20)
        other = peak_info(high, correct(high, 0, seed.frequency, seed.coefficients, window=WINDOW))
        self.assertEqual(other["windows"], 2)
        self.assertAlmostEqual(other["omega_rad_s"], seed.frequency, delta=2e-5)

    def test_short_separation_and_closed_limit(self):
        self.assertAlmostEqual(grazing_preload(), 913.023112, places=5)
        for preload in (913, 920):
            model = build(n0=preload)
            search = PeakSearch(sweep(10.9, 11.0), dof=1, step=0.0002)
            peak = search.solve(model, 10.951)
            row = peak_info(model, peak)
            if preload < grazing_preload():
                self.assertAlmostEqual(row["open_fraction"], 0.00226529, places=7)
            else:
                self.assertEqual(row["open_fraction"], 0)
                self.assertAlmostEqual(peak.frequency, sqrt(120 - 0.08), places=9)
                self.assertAlmostEqual(peak.amplitude, grazing_preload() / 40, places=9)

    def test_all_stick_and_failed_correction(self):
        model = build(kx=2)
        path = interval(model, 6.45, 6.5)
        row, peak = next(find_peaks(model, path))
        self.assertAlmostEqual(peak.frequency, sqrt(42 - 0.08), places=9)
        self.assertIsNone(row["growth"])
        self.assertIn("stuck", row["reason"])
        with patch("demo.contact_peaks.correct", side_effect=PeakNotFound("no bracket")):
            failed, peak = next(find_peaks(model, path))
        self.assertIsNone(peak)
        self.assertEqual(failed["kind"], "unresolved")
        self.assertIsNone(failed["omega_rad_s"])
        self.assertEqual(failed["reason"], "no bracket")

    def test_matching_does_not_interpolate_missing_peaks(self):
        paths = {("mu", 0.02): []}
        a = dict(
            axis="mu",
            value=0.02,
            dof="x",
            kind="stationary",
            omega_rad_s=10.28,
            A1x=1.57,
            A1y=17.38,
            windows=1,
            growth=0.07,
            open_fraction=0.38,
        )
        b = dict(a, omega_rad_s=10.35, growth=-0.2)
        run = (paths, [a, b])
        diff = compare(run, (paths, [b, dict(a, A1x=1.58)]))
        np.testing.assert_allclose(diff["A1x"], 0.01)
        for rows in ([b], [a, dict(b, growth=None)], [a, dict(b, kind="unresolved")]):
            with self.assertRaises(ValueError):
                compare(run, (paths, rows))
