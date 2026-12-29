"""Independent checks on force and displacement errors, DC and contact schedules."""

import unittest

import numpy as np
import torch

from nhp import HBConfig
from nhp.analysis import switch_change
from nhp.forces import Friction, Gap
from nhp.harmonic import refine_reaction, solve_receptance


class ReactionTests(unittest.TestCase):
    def test_lost_motion_digits_amplify_in_recovered_force(self):
        k = 5e6
        d = 2.0**-22
        missed = 5 * 2.0**-41
        g = np.array([[d + k * d - missed], [0.0]])
        G = np.ones((2, 1, 1))
        seed = np.array([[k * d], [0.0]])
        self.assertLess(missed, 1e-9)
        self.assertGreater(abs((k * (g - seed) - seed)[0, 0]), 1e-5)
        law = Gap([0], 0.0, k, integration="event")
        for method in ["analytic", "ad"]:
            q, r = refine_reaction(
                G, g, law, HBConfig(1, 32, method), seed, force_tol=1e-8, motion_tol=1e-9
            )
            np.testing.assert_allclose(q, g - r, rtol=0, atol=1e-16)
            self.assertLess(abs(k * q - r).max(), 1e-9)
            self.assertLess(abs(q + k * q - g).max(), 1e-9)
            self.assertTrue(np.all(q[0].imag == 0))
            self.assertTrue(np.all(r[0].imag == 0))
            with self.assertRaisesRegex(ArithmeticError, "motion"):
                refine_reaction(
                    G, g, law, HBConfig(1, 32, method), seed, force_tol=1e-8, motion_tol=1e-16
                )

    def test_coupled_nonsymmetric_blocks_and_reprojection(self):
        g = np.zeros((4, 2), complex)
        g[1] = [0.9 + 0.2j, 0.5 - 0.5j]
        G = np.zeros((4, 2, 2), complex)
        G[1:] = [[0.1 - 0.02j, 0.06], [-0.03, 0.2 - 0.01j]]
        law = Friction((0, 1), 1.0, 5.0, 0.4, 0.3, integration="event")
        q0, r0 = solve_receptance(G, g, law, HBConfig(3, 64, "analytic"))
        for method in ["analytic", "ad"]:
            q, r = refine_reaction(
                G, g, law, HBConfig(3, 64, method), r0 + 1e-4, force_tol=1e-10, motion_tol=1e-10
            )
            np.testing.assert_allclose(q, q0, atol=1e-10)
            np.testing.assert_allclose(r, r0, atol=1e-10)
            pairs = torch.tensor(np.stack((q.real, -q.imag), axis=1))
            f = law.project_fourier(pairs).numpy()
            np.testing.assert_allclose(f[:, 0] - 1j * f[:, 1], r, rtol=0, atol=1e-10)
        for bad in [r0[1:], r0 + 1j, r0 + np.nan]:
            with self.assertRaises(ValueError):
                refine_reaction(
                    G, g, law, HBConfig(3, 64, "analytic"), bad, force_tol=1e-8, motion_tol=1e-9
                )

    def test_change_of_branch_is_visible_even_at_tiny_amplitude(self):
        law = Friction((0, 1), 1.0, 5e6, 0.0, 0.3, integration="event")
        q = np.array([[0.0, -1e-9], [0.0, 1.25e-9]], complex)
        self.assertEqual(switch_change(law, q, q), (0.0, 0.0))
        shifted = q.copy()
        shifted[1] *= np.exp(0.1j)
        phase, width = switch_change(law, q, shifted)
        self.assertAlmostEqual(phase, 0.1)
        self.assertAlmostEqual(width, 0.0)
        opened = q.copy()
        opened[1] *= 0.4
        self.assertTrue(np.isinf(switch_change(law, q, opened)).all())
