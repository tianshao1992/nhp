"""2009 行波和合成测量，2015 偶次切线 / Controls independent of the original industrial data."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import tau

import numpy as np

from papers.geometry import MESH
from papers.waves import BLADES, WAVES, direct, impedance, response, ring

rig = import_module("papers.2009_rotating_rig.fem")
symmetry = import_module("papers.2015_symmetry_breaking.fem")
mesh = unittest.skipUnless(
    find_spec("skfem") and MESH.is_file(), "requires cached NDCSI4 and scikit-fem"
)


class WavesTests(unittest.TestCase):
    def test_signed_order_and_positive_damping_at_2680_hz(self):
        hz = 2680
        w = tau * hz
        for eo in (3, -3):
            mode = WAVES[:, eo]
            z = impedance(hz, 0, True) - impedance(hz, 0, False)
            shift = np.exp(-1j * eo * tau / 8)
            expected = 1e-6j * w * 1.1 * (1 - 0.55 * shift) / (1 + 30e-6j * w)
            np.testing.assert_allclose(z @ mode, expected * mode, atol=1e-14)
            self.assertGreater(expected.imag, 0)
        for bad in (-0.1, 1.1, np.nan):
            with self.assertRaises(ValueError):
                impedance(hz, bad, True)

    @mesh
    def test_order_synthesis_matches_full_ring_with_mistuning(self):
        g = ring(2680)
        for eo in (3, -3):
            q, strain = response(g, 2680, eo)
            full_q, full_strain = direct(2680, eo)
            np.testing.assert_allclose(q, full_q, rtol=1e-7)
            np.testing.assert_allclose(strain, full_strain, rtol=1e-7)
            self.assertGreater(np.ptp(abs(q)), 5)
            tuned, _ = response(g, 2680, eo, 0)
            np.testing.assert_allclose(tuned, tuned[0] * WAVES[:, eo] / WAVES[0, eo], atol=1e-6)


class RigTests(unittest.TestCase):
    def test_offset_and_second_order_recover_complex_phase(self):
        angle = np.linspace(0, tau, 97, endpoint=False)
        angle += 0.06 * np.sin(angle)
        phase = np.exp(7j * angle[:, None])
        q = np.exp(1j * BLADES)
        values = 0.1 + (phase * q).real + 0.2 * (phase**2).imag
        np.testing.assert_allclose(rig.estimate(angle, 7, values), q, atol=1e-12)
        with self.assertRaises(ValueError):
            # Exactly two samples per target cycle hide its sine coefficient.
            rig.estimate(np.arange(14) * tau / 14, 7, np.ones(14))

    def test_angle_fit_reduces_clock_bias(self):
        q = np.exp(1j * BLADES)
        nominal, tracked = rig.replay(2680, 7, q, np.random.default_rng(2009))
        self.assertGreater(np.min(abs(nominal - q)), 0.035)
        self.assertLess(np.max(abs(tracked - q)), 0.005)


class SymmetryTests(unittest.TestCase):
    def test_single_harmonic_threshold(self):
        # J00 = K0 + 3β |x1|²/2. At J00 = 0, F = |Z1 + 3β |x1|²/4| |x1|.
        z = np.array([-0.18, -2.2 + 0.016j])
        a = np.sqrt(-2 * z[0].real / (3 * symmetry.SPRING.k))
        exact = abs(z[1] + 0.75 * symmetry.SPRING.k * a**2) * a
        self.assertAlmostEqual(symmetry.critical(z), exact, places=9)
        with self.assertRaises(ValueError):
            symmetry.critical(np.array([0.18, -2.2 + 0.016j]))

    @mesh
    def test_even_tangent_and_independent_mirrors(self):
        z = symmetry.stiffness(9)
        load = symmetry.critical(z)
        self.assertAlmostEqual(load, 1.829757, places=5)
        self.assertAlmostEqual(load, symmetry.critical(z[:6]), places=6)
        self.assertGreater(abs(load - symmetry.critical(z[:2])), 0.005)
        for offset in (-0.01, 0.01):
            x, _ = symmetry.state(z, load + offset)
            self.assertLess(max(abs(x[::2])), 1e-9)
            self.assertGreater(offset * symmetry.even_mode(z, x), 0)
        rows = symmetry.branches(z, np.linspace(0, load * 0.98, 20))
        self.assertAlmostEqual(rows[0]["left_um"], -1.0)
        self.assertAlmostEqual(rows[0]["right_um"], 1.0)
        self.assertTrue(0.01 < rows[-1]["right_um"] < 0.2)
        self.assertLess(max(r["mirror_um"] for r in rows), 1e-8)
        self.assertLess(max(r["residual_N"] for r in rows), 1e-9)
