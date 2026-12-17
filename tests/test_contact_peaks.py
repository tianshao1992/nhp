"""Regression checks for frictional separation and first-harmonic local peaks."""

import unittest
from importlib import import_module

import numpy as np
import torch

from demo.contact_peaks import (
    BASE,
    TRACK,
    WINDOW,
    build,
    calculate,
    loci,
    open_fraction,
    sweep,
    trace,
)
from nhp import PeakSearch


class ContactPeaks(unittest.TestCase):
    def test_parameter_grid_and_original_frequency_window(self):
        self.assertEqual(WINDOW, (5.3, 12.4))
        for key, limits in dict(kx=(2, 160), ky=(5, 180), n0=(10, 1200), mu=(0.02, 1)).items():
            grid = TRACK[key]
            self.assertEqual((min(grid), max(grid)), limits)
            self.assertIn(BASE[key], grid)
            self.assertTrue(np.all(np.diff(grid) > 0))

    def test_upper_arc_reenters_the_same_frequency_window(self):
        paths, rows = calculate(grid={"ky": [180]})
        low, high = paths["ky", 180], paths["ky", 180, "upper"]
        self.assertEqual(low[0]["omega_rad_s"], WINDOW[0])
        for row in (low[-1], high[0], high[-1]):
            self.assertEqual(row["omega_rad_s"], WINDOW[1])
        self.assertLess(low[-1]["A1y"], high[-1]["A1y"])
        self.assertLess(high[-1]["A1y"], high[0]["A1y"])
        self.assertTrue(all(5.3 <= r["omega_rad_s"] <= 12.4 for r in low + high))
        peaks = {r["target"]: r for r in rows}
        self.assertEqual(peaks["x_main"]["branch"], "forward")
        for target, w in (("x_local", 12.27272964), ("y_main", 12.15897300)):
            self.assertEqual(peaks[target]["branch"], "upper")
            self.assertAlmostEqual(peaks[target]["omega_rad_s"], w, places=7)
            self.assertLess(peaks[target]["residual"], 1e-8)

    def test_no_line_between_missing_peaks_or_distinct_branches(self):
        # Minimal records exercise grouping only, no model output is used.
        stable = dict(
            axis="mu", value=0.02, kind="stationary", dof="x", omega_rad_s=10.35, growth=-0.2
        )
        rows = [stable, dict(stable, omega_rad_s=10.28, growth=0.067), dict(stable, value=0.06)]
        peaks = list(loci(rows, {"mu": [0.02, 0.04, 0.06]}))
        high = [p for p in peaks if p["target"] == "x_local"]
        extra = [p for p in peaks if p["target"] == "x_unstable"]
        self.assertEqual([p["segment"] for p in high], [1, None, 2])
        self.assertIsNone(high[1]["omega_rad_s"])
        self.assertEqual([p["segment"] for p in extra], [1, None, None])

    def test_fixed_lower_edge_for_low_preload(self):
        paths, peaks = calculate(grid={"n0": [60]})
        self.assertEqual(paths["n0", 60][0]["omega_rad_s"], 5.3)
        self.assertEqual(len(peaks), 3)
        for row in peaks:
            self.assertEqual(row["kind"], "stationary")
            self.assertGreater(row["left_slope"], 0)
            self.assertLess(row["right_slope"], 0)

    def test_balanced_model_and_event_duration(self):
        p = build()
        reference = import_module("examples.2003_friction_interface.cases").coupled(True)
        self.assertEqual(p.config, reference.config)
        for field in ("K", "C", "M"):
            torch.testing.assert_close(getattr(p.model, field), getattr(reference.model, field))
        torch.testing.assert_close(p.fl.get_f(0), reference.fl.get_f(0))
        for field in ("kx", "ky", "n0", "mu", "integration"):
            self.assertEqual(getattr(p.fn, field), getattr(reference.fn, field))
        # N_trial = 300 + 600 sin θ.  The open interval is (7π/6, 11π/6).
        q = torch.zeros(1, p.size, dtype=torch.float64)
        self.assertEqual(open_fraction(p, q), 0)
        q[0, p.harmonic_slice(1, 1)] = torch.tensor([0.0, 15.0], dtype=q.dtype)
        self.assertAlmostEqual(open_fraction(p, q), 1 / 3, places=12)

    @classmethod
    def setUpClass(cls):
        cls.states = list(sweep(10.1, 10.55).steps(build()))

    def test_separated_peak_both_backends(self):
        freq, q, _ = min(self.states, key=lambda state: abs(float(state[0]) - 10.46))
        search = PeakSearch(sweep(9.7, 11.3), dof=0)
        for method in ("analytic", "ad"):
            with self.subTest(method=method):
                p = build(derivatives=method)
                peak = search.solve(p, float(freq), coefficients=q)
                self.assertEqual(peak.kind, "stationary")
                self.assertAlmostEqual(peak.frequency, 10.46036273, places=7)
                self.assertAlmostEqual(peak.amplitude, 2.23794560, places=7)
                self.assertAlmostEqual(open_fraction(p, peak.coefficients), 0.41462726, places=7)
                self.assertLess(abs(peak.slope), 1e-7)
                self.assertLess(peak.residual, 1e-8)

        # Doubling H probes truncation independently of agreement between Jacobians.
        high = build(harmonics=20)
        seed20 = torch.zeros(1, high.size, dtype=q.dtype)
        seed20[:, : q.shape[1]] = q
        refined = search.solve(high, float(freq), coefficients=seed20)
        self.assertAlmostEqual(refined.frequency, 10.46036273, delta=1e-5)
        self.assertAlmostEqual(refined.amplitude, 2.23794560, delta=5e-6)
        self.assertAlmostEqual(open_fraction(high, refined.coefficients), 0.41462726, delta=1e-5)

    def test_sweep_keeps_both_folds(self):
        states = self.states
        w = np.array([float(freq) for freq, _, _ in states])
        self.assertLess(max(info.residual_norm for _, _, info in states), 1e-8)
        self.assertEqual(np.count_nonzero(np.diff(np.sign(np.diff(w)))), 2)

    def test_locus_and_one_way_coupling(self):
        # Solve three nearby cases on the same branch, without archived tables.
        rows = list(trace("mu", "y_main", values=[0.29, 0.30, 0.31]))
        for p in rows:
            self.assertEqual(p["kind"], "stationary")
            self.assertGreater(p["left_slope"], 0)
            self.assertLess(p["right_slope"], 0)
            self.assertGreater(p["open_fraction"], 0.4)
        for field in ("omega_rad_s", "A1y", "open_fraction"):
            self.assertLess(np.ptp([p[field] for p in rows]), 1e-8)
        self.assertGreater(np.ptp([p["A1x"] for p in rows]), 1e-3)
