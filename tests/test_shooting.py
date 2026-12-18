"""Shared phase evaluation, transition matrices and Petrov load convention."""

import unittest

import numpy as np
from scipy.integrate import solve_ivp

from nhp.models.petrov import friction_contact
from nhp.shooting import checked_root, linear_segment, wave


class ShootingTests(unittest.TestCase):
    def test_dc_slot_and_phase_derivative(self):
        t = np.linspace(0, 6, 9)
        q = [1, 99, 2, 0, 0, -3]
        np.testing.assert_allclose(wave(q, t), 1 + 2 * np.cos(t) - 3 * np.sin(2 * t))
        np.testing.assert_allclose(wave(q, t, 1), -2 * np.sin(t) - 6 * np.cos(2 * t), atol=1e-12)

    def test_affine_flow_and_transition(self):
        t = np.linspace(0, 1.5, 23)
        initial = np.array([2.0, -5.0])
        x, phi = linear_segment(40, 6, 0.4, t, -10, initial, damping=0.3, drive=12)

        def rhs(time, z):
            return [z[1], 12 * np.sin(6 * time + 0.4) - 10 - 40 * z[0] - 0.3 * z[1]]

        delta = np.array([0.25, -0.7])
        direct = solve_ivp(rhs, (0, t[-1]), initial + delta, t_eval=t, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(x + phi @ delta, direct.y.T, atol=2e-9)
        with self.assertRaises(ValueError):
            linear_segment(1, 1, 0, t, 0, initial, damping=0, drive=1)

    def test_reject_false_closure(self):
        with self.assertRaises(RuntimeError):
            checked_root(lambda x: x**2 + 1, [0.1])

    def test_preload_is_compensated_only_once(self):
        for p in (300.0, -50.0):
            first, second = (friction_contact(n0=p, balanced=b) for b in (True, False))
            load = first.forcing(first.scalar(8.0)) - second.forcing(second.scalar(8.0))
            self.assertEqual(load[0, 1].item(), max(p, 0))
            self.assertEqual(load.abs().sum().item(), max(p, 0))
