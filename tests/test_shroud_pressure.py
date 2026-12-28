"""Distributed pressure in physical force coordinates, no FE mesh required."""

import unittest
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid

pressure = import_module("papers.2011_multiparametric_peaks.pressure")


class PressureTests(unittest.TestCase):
    def setUp(self):
        self.w = np.array([0.25, 0.75])
        self.face = np.array([[2.0, 0, 0], [1.0, 0, 1.0]])
        self.d = pressure.radial(self.face, self.w)
        self.law = Law(0.5, 0.4, 0.4, 0.3, 64)
        self.g = np.zeros((2, 6, 6), complex)
        self.free = np.zeros((2, 6), complex)

    def test_point_offsets_match_independent_laws_and_replay(self):
        q = np.zeros((2, 3, 3))
        q[:, 0, 1] = 1.0
        q[:, 1, 1:3] = [0.7, 0.1]
        q[:, 2, 1:3] = [0.2, 0.8]
        delta = np.array([0.3, -0.1])
        for method in ("return", "continuous"):
            law = replace(self.law, method=method)
            grid = PhaseGrid(2)
            inputs = delta.copy()
            eq = JenkinsBalance(self.g, self.free, self.w, law, grid=grid, preload_offset=inputs)
            inputs[:] = 0
            orbit = eq.orbit(q)
            self.assertEqual(list(orbit.opened > 0), [False, True])
            self.assertTrue(orbit.slipped.all())
            np.testing.assert_allclose(
                orbit.reaction, grid.reaction(q, self.w, law, preload_offset=delta), atol=2e-10
            )
            for j, offset in enumerate(delta):
                single = JenkinsBalance(
                    self.g[:, :3, :3],
                    self.free[:, :3],
                    [1],
                    replace(law, preload=law.preload + offset),
                    grid=grid,
                ).orbit(q[j : j + 1])
                np.testing.assert_allclose(
                    orbit.reaction[:, j], self.w[j] * single.reaction[:, 0], atol=2e-11
                )
                self.assertAlmostEqual(orbit.work[j], self.w[j] * single.work[0], delta=1e-10)

    def test_shifted_stick_limit_and_reference_reaction(self):
        q = np.zeros((2, 3, 3))
        q[:, 1, 1] = 0.36
        eq = JenkinsBalance(self.g, self.free, self.w, self.law, preload_offset=[0.3, -0.1])
        orbit = eq.orbit(q)
        np.testing.assert_allclose(orbit.reaction[0, :, 0], 0, atol=1e-14)
        np.testing.assert_array_equal(orbit.slipped, [False, True])
        self.assertLess(orbit.false_stick(self.law).max(), 1e-10)
        self.assertGreater(replace(orbit, preload_offset=None).false_stick(self.law)[0], 0.01)

    def test_invalid_point_preloads_are_rejected_in_both_paths(self):
        for offset in (-0.1, [-0.1], [-0.41, 0], [np.nan, 0], [0.1j, 0]):
            with self.assertRaises(ValueError):
                JenkinsBalance(self.g, self.free, self.w, self.law, preload_offset=offset)
            with self.assertRaises(ValueError):
                PhaseGrid().reaction(np.zeros((2, 3, 3)), self.w, self.law, preload_offset=offset)

    def test_total_load_and_invalid_profiles(self):
        model = SimpleNamespace(surf=SimpleNamespace(area=self.w), law=self.law)
        np.testing.assert_allclose(self.d, [1.0, -1 / 3], atol=1e-15)
        self.assertAlmostEqual(self.w @ (0.4 + 0.3 * self.d), 0.4)
        for direction, t in [(self.d, [0.1, 0.2]), (self.d, -0.5), ([1, -1], 0), (self.d, 1j)]:
            with self.assertRaises(ValueError):
                pressure.profile(model, direction, 0.4, t)
        with self.assertRaises(ValueError):
            pressure.radial(np.ones_like(self.face), self.w)

    def test_fixed_frequency_curvature_can_give_the_wrong_answer(self):
        # A=1−(f−2P)²+P²+2t². Fixed-f A_PP=−6 but the peak is minimal.
        h = np.array([[-2, 4, 0], [4, -6, 0], [0, 0, 4]], float)
        np.testing.assert_allclose(pressure.envelope(h), np.diag([2, 4]))
        for bad in (-h, h - np.diag([0, 0, 5]), h + np.triu(np.ones((3, 3)), k=1)):
            with self.assertRaises(ArithmeticError):
                pressure.envelope(bad)

    def test_scaled_joint_stationarity_detects_a_saddle(self):
        from papers.shroud import Anchor, Surface

        model = Anchor(Surface(self.w, None), replace(self.law, method="continuous"), [], [], 106)
        seed = SimpleNamespace(
            hz=106, case=SimpleNamespace(law=model.law, orbit=SimpleNamespace(preload_offset=None))
        )

        def curve(m, f, seed, *, by_point):
            p = m.law.preload - 0.41
            t = m.preload_offset[0] - 0.09
            x = f - 106 - 2 * p - 3 * t
            dp, dt = 4 * x + 2 * p, 6 * x + 4 * sign * t
            local = np.linalg.solve(np.vstack([np.ones(2), self.d]), [dp, dt])
            return SimpleNamespace(
                hz=f,
                amplitude=1 - x * x + p * p + 2 * sign * t * t,
                local={"preload": local},
                slopes={"hz": -2 * x, "preload": dp},
            )

        with patch.object(pressure.peaks, "evaluate", curve):
            sign = 1
            top, tilt, _, curvature = pressure.design(model, seed, self.d)
            self.assertAlmostEqual(tilt, 0.09, places=9)
            self.assertAlmostEqual(top.hz, 106, places=9)
            np.testing.assert_allclose(curvature, np.diag([2, 4]), atol=1e-9)
            sign = -1
            with self.assertRaisesRegex(ArithmeticError, "local minimum"):
                pressure.design(model, seed, self.d)
