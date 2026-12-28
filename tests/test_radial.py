"""合成频响验算与可选实测回归。No downloads during testing."""

import unittest
from importlib.util import find_spec

import numpy as np

from research.mistuning import radial


class RadialTest(unittest.TestCase):
    def test_second_impact(self):
        force = np.zeros(2400)
        force[[500, 700]] = 10.0, 5.0  # close ringing, within the 0.5 ms guard
        self.assertEqual(radial.second_peak(force), 0)
        force[1500] = 3
        self.assertAlmostEqual(radial.second_peak(force), 0.3)

    def test_weak_excitation(self):
        force = np.array([[1j, -2], [1e-6, 3j]])
        h = np.array([1 - 3j, 4 + 2j])
        velocity = force * h
        velocity[1, 0] += 0.01
        np.testing.assert_allclose(radial.mobility(force, velocity), h, atol=2e-8)
        baseline = radial.mobility(force, velocity, weighted=False)
        self.assertGreater(abs(baseline[0] - h[0]), 4000)
        force[1, 0] = 0
        with self.assertRaisesRegex(ValueError, "excitation"):
            radial.mobility(force, velocity, weighted=False)
        np.testing.assert_allclose(radial.mobility(force, velocity), h, atol=2e-8)
        force[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "excitation"):
            radial.mobility(force, velocity)

    def test_sub_bin_mode(self):
        freq = np.arange(4600, 4901, 4)
        r = freq / 4755.14
        h = (1 + 2j) * 1j * r / (1 - r**2 + 2j * 0.006 * r) + (1 - 0.5j)
        peak, natural, damping, err = radial.fit(freq, h)
        self.assertGreater(abs(peak - 4755.14), 0.5)
        self.assertAlmostEqual(natural, 4755.14, places=5)
        self.assertAlmostEqual(damping, 0.006, places=7)
        self.assertLess(err, 1e-7)
        with self.assertRaises(ValueError):
            radial.fit(freq, np.ones_like(freq))

    @unittest.skipUnless(
        radial.DATA.is_file() and find_spec("h5py"), "Optional Figshare data or h5py missing"
    )
    def test_measured_holdout(self):
        freq, force, velocity, multi, ratios = radial.read()
        self.assertEqual(force.shape, (100, 4751))
        self.assertEqual(multi.sum(), 53)
        np.testing.assert_array_equal(ratios >= 0.2, multi)
        self.assertEqual(np.count_nonzero((ratios >= 0.5) != multi), 23)
        h = radial.mobility(force[:50], velocity[:50])
        band = abs(freq - 4750) <= 150
        self.assertAlmostEqual(radial.fit(freq[band], h[band])[1], 4755.574, places=2)
        band = freq <= 10_000
        test = (np.arange(len(multi)) >= 50) & ~multi
        measured = velocity[test][:, band]
        error = force[test][:, band] * h[band] - measured
        self.assertAlmostEqual(np.linalg.norm(error) / np.linalg.norm(measured), 0.016352, places=5)
