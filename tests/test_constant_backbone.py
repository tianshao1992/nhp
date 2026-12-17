"""GT2006-90147. Verify the observables and preserve breaks in the peak locus."""

import unittest
from importlib import import_module
from math import sqrt

import numpy as np

from examples.peak_support import damper, waveform

constant = import_module("examples.2006_direct_resonance.constant")


class ConstantLoadBackbone(unittest.TestCase):
    def test_stick_limit(self):
        p = damper(loss=True, kt=5, preload=2000)
        for harmonic in (False, True):
            w, q = constant.correct(p, 6.71, None, harmonic=harmonic)
            self.assertAlmostEqual(w, sqrt(45), places=8)
            self.assertAlmostEqual(waveform(p, q), 100 / 1.6, places=8)
            self.assertAlmostEqual(float(q[0, 2:4].norm()), 100 / 1.6, places=8)

    def test_distinct_stationary_observables(self):
        p = damper(loss=True, kt=30, preload=300)
        w, q = constant.correct(p, 6.85, None, harmonic=False)
        wh, qh = constant.correct(p, w, q, harmonic=True)
        self.assertAlmostEqual(w, 6.848210792, places=7)
        self.assertAlmostEqual(wh, 6.848622407, places=7)
        self.assertGreater(waveform(p, q), waveform(p, qh))
        self.assertGreater(qh[0, 2:4].norm(), q[0, 2:4].norm())
        for freq, coeff in [(w, q), (wh, qh)]:
            residual, _ = p.equilibrium(coeff, p.scalar(freq), False)
            self.assertLess(float(residual.norm()), 1e-8)

    def test_split_unconfirmed_points_without_sorting(self):
        def peak(w):
            return dict(
                omega=w, max_x=5, harmonic_omega=w + 0.1, harmonic_peak=4, method="stationary"
            )

        rows = [peak(w) for w in (6, 8, 7, 5)]
        rows[1]["harmonic_peak"] = None
        rows[2]["method"] = "arc point"
        x, y = constant.coordinates(rows, harmonic=False)
        np.testing.assert_allclose(x, [6, 8, np.nan, 5])
        np.testing.assert_allclose(y, [5, 5, np.nan, 5])
        x, y = constant.coordinates(rows, harmonic=True)
        np.testing.assert_allclose(x, [6.1, np.nan, 7.1, 5.1])
        np.testing.assert_allclose(y, [4, np.nan, 4, 4])
