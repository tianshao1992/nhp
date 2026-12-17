"""Regression checks for frictional separation and first-harmonic local peaks."""

import unittest
from importlib import import_module

import numpy as np
import torch

from demo.contact_peaks import build, open_fraction, sweep, trace
from nhp import PeakSearch


class ContactPeaks(unittest.TestCase):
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
