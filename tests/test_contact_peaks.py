"""Regression checks for frictional separation and first-harmonic local peaks."""

import unittest
from importlib import import_module

import numpy as np
import torch

from demo.contact_peaks import (
    BASE,
    PRELOAD_LIMITS,
    TRACK,
    WINDOW,
    build,
    calculate,
    contact_intervals,
    loci,
    open_fraction,
    peak_info,
    preload_bounds,
    scan,
    sweep,
    trace,
)
from nhp import NewtonSolver, PeakSearch


class ContactPeaks(unittest.TestCase):
    def test_parameter_grid_and_original_frequency_window(self):
        self.assertEqual(WINDOW, (5.3, 12.4))
        for key, limits in dict(kx=(2, 160), ky=(5, 180), n0=(-1200, 4000), mu=(0.02, 1)).items():
            grid = TRACK[key]
            self.assertEqual((min(grid), max(grid)), limits)
            self.assertIn(BASE[key], grid)
            self.assertTrue(np.all(np.diff(grid) > 0))

    def test_preload_limits_match_the_linear_responses(self):
        self.assertEqual(len(TRACK["n0"]), 102)
        paths, peaks = calculate(grid={"n0": PRELOAD_LIMITS})
        for n0, stiffness in [(-1200, (40, 80)), (4000, (70, 120))]:
            with self.subTest(n0=n0):
                curve = paths["n0", n0]
                w = np.array([r["omega_rad_s"] for r in curve])
                np.testing.assert_allclose(w[[0, -1]], WINDOW)
                self.assertTrue(all(r["open_fraction"] == float(n0 < 0) for r in curve))
                tips = [r for r in peaks if r["value"] == n0 and r["kind"]]
                self.assertEqual([p["target"] for p in tips], ["x_main", "y_main"])
                for axis, k, tip in zip("xy", stiffness, tips, strict=True):
                    field = "A1" + axis
                    expected = 100 / np.hypot(k - w**2, 0.4 * w)
                    np.testing.assert_allclose(
                        [r[field] for r in curve], expected, rtol=0, atol=1e-8
                    )
                    self.assertEqual(tip["sequence"], "open" if n0 < 0 else "elastic")
                    self.assertEqual(tip["limit"], tip["sequence"])
                    self.assertEqual(tip["segment"], 1)
                    self.assertAlmostEqual(tip["omega_rad_s"], np.sqrt(k - 0.08), places=8)
                    self.assertAlmostEqual(tip[field], 250 / np.sqrt(k - 0.04), places=8)

    def test_arc_correction_at_nearby_folds(self):
        # The usual ω±0.0001 check straddles the upper fold and cannot verify this peak.
        for n0, expected in [(-751, 9.18160636), (-749, 9.18316441)]:
            with self.subTest(n0=n0):
                _, candidates = scan("n0", n0)
                row, peak = next((r, p) for r, p in candidates if r["dof"] == "x" and r["seed"] > 9)
                self.assertEqual(row["slope_coordinate"], "arc")
                self.assertAlmostEqual(peak.frequency, expected, places=7)
                self.assertLess(peak.residual, 1e-9)
                self.assertGreater(peak.left.slope, 0)
                self.assertLess(peak.right.slope, 0)
                self.assertEqual(row["growth"] > 0, n0 == -749)

    def test_peak_changes_to_a_corner_before_full_stick(self):
        search = PeakSearch(sweep(*WINDOW), dof=0, step=0.002, check_step=1e-5)
        for method in ("analytic", "ad"):
            with self.subTest(method=method):
                model = build(n0=2989.978, derivatives=method)
                peak = search.solve(model, 8.36226)
                self.assertEqual(peak.kind, "corner")
                self.assertAlmostEqual(preload_bounds(peak.frequency)[2], 2989.978, places=7)
                self.assertGreater(peak.left.slope, 0)
                self.assertLess(peak.right.slope, 0)
                row = peak_info(model, peak)
                self.assertIsNone(row["slope"])
                self.assertEqual(row["left_sequence"], "elastic")
                self.assertEqual(row["right_sequence"], "elastic/positive/elastic/negative")

    def test_zero_preload_and_permanent_contact_with_slip(self):
        for method in ("analytic", "ad"):
            with self.subTest(method=method):
                zero = build(n0=0, derivatives=method)
                q = NewtonSolver(zero).solve_w_X(9.85)
                self.assertAlmostEqual(open_fraction(zero, q), 0.5504844, places=6)
                closed = build(n0=1200, derivatives=method)
                q = NewtonSolver(closed).solve_w_X(8.35)
                self.assertEqual(open_fraction(closed, q), 0)
                slip = sum(t for name, t in contact_intervals(closed, q) if name != "elastic")
                self.assertAlmostEqual(slip / (2 * np.pi), 0.2218429, places=6)

    def test_events_on_both_sides_of_preload_bounds(self):
        # 在三个边界附近分别检查接触、分离和微滑移。Use integer loads on either side.
        w = np.array([np.sqrt(80 - 0.08), np.sqrt(120 - 0.08), 8.36184])
        bounds = np.diag(preload_bounds(w))
        np.testing.assert_allclose(
            bounds, [-1118.313602, 913.023112, 2989.979227], rtol=0, atol=1e-5
        )

        def states(n0, omega):
            model = build(n0=n0)
            q = NewtonSolver(model, max_iter=80, max_err=1e-11).solve_w_X(omega)
            return {s for s, _ in contact_intervals(model, q)}

        self.assertEqual(states(-1119, w[0]), {"open"})
        self.assertNotEqual(states(-1118, w[0]), {"open"})
        self.assertIn("open", states(913, w[1]))
        self.assertNotIn("open", states(914, w[1]))
        self.assertNotEqual(states(2989, w[2]), {"elastic"})
        self.assertEqual(states(2990, w[2]), {"elastic"})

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
