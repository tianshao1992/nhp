"""Independent checks of the two prescribed-motion friction laws."""

import unittest
from importlib import import_module
from math import pi

import numpy as np
import torch

from nhp.forces import Friction, asperity_force, drifting_slider
from nhp.forces.analytic.fourier import sampled_basis
from nhp.forces.analytic.projection import DeriveAFT
from nhp.forces.auto.projection import AutoAFT


class FrictionTests(unittest.TestCase):
    def test_normal_phase_derivative(self):
        q = torch.tensor([[0.0, 0.0, 0.7, 2.0, 0.2, 0.3]], dtype=torch.double)
        for rule in ("aft", "event"):
            for phase in (-pi / 2, pi / 2):

                def evaluate(backend, amplitude):
                    f = Friction((0,), 30, 0, 100, 0.3, a0=amplitude, integration=rule, phase=phase)
                    f.setfrom("a0", amplitude)
                    op = backend(3, 97, 1, f)
                    op.process(q)
                    return op.get_vector(), op.get_jacobian(), op.get_vector(f.a0)

                derived = evaluate(DeriveAFT, 40.0)
                for actual, expected in zip(derived, evaluate(AutoAFT, 40.0)):
                    torch.testing.assert_close(actual, expected, atol=2e-8, rtol=2e-8)
                h = 1e-4
                fd = (evaluate(DeriveAFT, 40 + h)[0] - evaluate(DeriveAFT, 40 - h)[0]) / (2 * h)
                torch.testing.assert_close(derived[-1], fd, atol=1e-8, rtol=1e-7)
        with self.assertRaises(ValueError):
            Friction((0,), 30, 20, 100, 0.3, phase=1.0)

    def test_shear_agrees_with_independent_time_stepping(self):
        q = np.array([0.3, 0, 1, 5, -0.6, 2])
        B, P = sampled_basis(3, 32768)
        for drift in (0.0, 2.0, -2.0):
            y = B @ q + drift * np.arange(len(B)) * 2 * pi / len(B)
            dy = np.diff(y, append=y[0] + drift * 2 * pi)
            force = 0.0
            history = np.empty(len(B))
            for _ in range(2):
                for i, dx in enumerate(dy):
                    history[i] = force
                    force = min(240.0, max(-240.0, force + 100 * dx))
            shear, jac = drifting_slider(q, drift, 100.0, 240.0)
            np.testing.assert_allclose(shear, P @ history, atol=8e-6, rtol=0)
            direction = np.array([0.3, 0.0, 0.1, -0.4, 0.2, 0.7])
            h = 1e-5
            fp = drifting_slider(q + h * direction, drift, 100, 240)[0]
            fm = drifting_slider(q - h * direction, drift, 100, 240)[0]
            np.testing.assert_allclose(jac @ direction, (fp - fm) / (2 * h), atol=5e-7, rtol=1e-7)

    def test_full_slip_and_macroslip_energy(self):
        shear, jac = drifting_slider([0, 0, 1, 2], 4.0, 100, 240)
        np.testing.assert_allclose(shear, [240.0, 0, 0, 0], atol=1e-11)
        np.testing.assert_allclose(jac, 0, atol=1e-12)
        model = import_module("examples.2011_flutter_energy.run")
        for a in (0.001, 0.009, 0.05):
            self.assertAlmostEqual(model.dissipation(a, 90.0), 360 * max(a - 0.009, 0))
        rubbing = import_module("examples.2019_high_energy_rubbing.run")
        branch = rubbing.sweep(250, step=3.0)
        w = branch[:, 0]
        np.testing.assert_allclose(branch[:, 2], -6, atol=1e-9)
        np.testing.assert_allclose(branch[:, 1], 100 / np.hypot(40 - w**2, 0.4 * w), rtol=5e-7)

    def test_transient_force_update_and_separation(self):
        t = np.linspace(0, 5, 501)
        u = np.column_stack((2 * np.sin(t), 0.5 * np.cos(t)))
        n = 100 + 25 * np.sin(t)
        n[90:93] = 0
        k = 50 - t
        f = asperity_force(t, u, n, k, 0.3, c=100)
        norm = np.linalg.norm(f, axis=1)
        np.testing.assert_array_equal(f[90:93], 0)
        mask = np.flatnonzero(norm > 0)
        limit = 0.3 * n[mask]
        self.assertTrue(np.all(norm[mask] < limit))
        tip = u - f / k[:, None]
        velocity = (tip[mask] - tip[mask - 1]) / 0.01
        speed = np.tan(pi * norm[mask] / (2 * limit)) / 100
        np.testing.assert_allclose(velocity, f[mask] * (speed / norm[mask])[:, None], atol=2e-9)
        with self.assertRaises(ValueError):
            asperity_force(t[::-1], u, n, k, 0.3)
