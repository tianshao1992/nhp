"""Turning phases of the normal displacement, including fully closed high-order orbits."""

from importlib import import_module
from math import pi, tau
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from nhp.forces.analytic.fourier import basis
from papers.response import turning_phases

arcs = import_module("papers.2018_instability_boundary.symmetry_arcs")
drive = import_module("papers.2022_contadyn_validation.fem")


def shifted_minimum(h, alpha, clearance):
    """g = clearance + 1 - cos(t) + c (1 - cos(H t)), t=θ−α, cH² < 1."""
    c = 0.15 / h**2
    q = np.zeros((h + 1, 2))
    q[0, 0] = clearance + 1 + c
    q[1] = [-np.cos(alpha), -np.sin(alpha)]
    q[h] = -c * np.array([np.cos(h * alpha), np.sin(h * alpha)])
    return q


class PaperGrazingTests(TestCase):
    def test_minimum_with_offset_and_period_cut(self):
        for h in (5, 12, 15, 31):
            for alpha in (0.0, 1.07, tau - 1e-4):
                with self.subTest(h=h, alpha=alpha):
                    q = shifted_minimum(h, alpha, 0.2)
                    phases = turning_phases(q)
                    self.assertEqual(len(phases), 2)
                    self.assertTrue(np.all((phases >= 0) & (phases < tau)))
                    value = basis(phases, h + 1) @ q.ravel()
                    self.assertAlmostEqual(float(drive.minimum(q)), 0.2, places=12)
                    self.assertAlmostEqual(float(value.min()), 0.2, places=12)
                    self.assertAlmostEqual(float(phases[value.argmin()]), alpha, places=10)

    def test_two_distinct_minima_and_opening(self):
        q = np.zeros((16, 2))
        q[0, 0] = 0.8
        q[2, 1] = -1
        q[4, 0] = 0.025
        phases = turning_phases(q)
        self.assertEqual(len(phases), 4)
        self.assertAlmostEqual(float(drive.minimum(q)), -0.225, places=12)
        np.testing.assert_allclose(phases, pi / 4 + np.arange(4) * pi / 2, atol=1e-11, rtol=0)

    def test_near_grazing_is_not_certified_by_positive_endpoints(self):
        def orbit(delta):
            q = shifted_minimum(15, 1.07, delta)
            x = np.zeros((16, 8), complex)
            x[1, :] = 1
            x[:, 0] = q[:, 0] - 1j * q[:, 1]
            x[0] -= arcs.P / arcs.KN
            return x

        check = arcs.contact_state(orbit(1e-4))
        self.assertEqual(check["closed_joints"], 1)
        self.assertAlmostEqual(check["speed_um_rad"], 1, places=11)
        with self.assertRaisesRegex(ArithmeticError, "tangential"):
            arcs.contact_state(orbit(1e-9))

    def test_constant_invalid_and_unresolved_cases(self):
        q = np.zeros((3, 2))
        q[0, 0] = -0.75
        self.assertEqual(float(drive.minimum(q)), -0.75)
        for invalid in (np.ones((2, 3)), np.ones(3), np.empty((0, 2)), np.array([[np.nan, 0.0]])):
            with self.assertRaises(ValueError):
                turning_phases(invalid)
        with patch(
            "papers.response.find_crossings",
            return_value=(np.array([0.0, tau]), np.array([False, False]), np.array([True])),
        ):
            with self.assertRaisesRegex(ArithmeticError, "stationary"):
                turning_phases(shifted_minimum(15, 1.07, 0.2))

    def test_compressive_bias_can_hide_a_negative_trial_force(self):
        # All d_n are negative. Zeros of d_n do not bracket lift-off at -p/k_n.
        q = 0.15 * shifted_minimum(15, 1.30, 0.0)
        q[0, 0] -= 0.55
        min_trial = drive.PRELOAD + drive.KN * drive.minimum(q)
        self.assertAlmostEqual(min_trial, -0.016, places=12)
        endpoint = drive.PRELOAD + drive.KN * q[:, 0].sum()
        self.assertGreater(endpoint, 0.0)
        self.assertAlmostEqual(-min_trial / drive.KN, 0.0727272727272727, places=12)
