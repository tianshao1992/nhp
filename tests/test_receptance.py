"""固定频率的独立对照 / Same contact, full KCM and condensed flexibility."""

import unittest
from math import pi

import numpy as np

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver
from nhp.forces import Friction
from nhp.harmonic import solve_receptance


class ReceptanceTests(unittest.TestCase):
    def test_same_contact_as_kcm_including_real_dc(self):
        k = np.array([[6.0, 0.4], [0.4, 9.0]])
        m = np.eye(2)
        c = np.array([[0.12, 0.02], [0.02, 0.25]])
        model = Model(M=m, C=c, K=k)
        force = Friction((0, 1), 2.0, 4.0, 0.2, 0.3, integration="event")
        load = HarmonicLoad((0, 1), cosine=[1.0, 0.0], sine=[0.0, 1.0])
        config = HBConfig(3, 128, "analytic")
        hb = HarmonicBalance(model, load, force, config)
        w = pi / 2
        x = NewtonSolver(hb, max_err=1e-11).solve_w_X(w).reshape(-1, 2, 2).numpy()
        expected = x[:, 0] - 1j * x[:, 1]
        G = np.stack([np.linalg.inv(k - t * t * m + 1j * t * c) for t in w * np.arange(4)])
        g = np.zeros_like(expected)
        g[1] = G[1] @ [1, -1j]
        self.assertGreater(abs(expected[0, 1]), 1e-5)
        for backend in ("analytic", "ad"):
            d, f = solve_receptance(G, g, force, HBConfig(3, 128, backend))
            np.testing.assert_allclose(d, expected, atol=1e-10)
            np.testing.assert_allclose(d + np.einsum("hij,hj->hi", G, f), g, atol=1e-10)
            np.testing.assert_array_equal(d[0].imag, 0.0)

    def test_blocked_response_can_carry_mean_reaction(self):
        G = np.zeros((3, 2, 2), complex)
        G[1] = [[0.1, 0.02j], [-0.01j, 0.1]]
        g = np.zeros((3, 2), complex)
        g[1] = [0.8, 0.7j]
        fn = Friction((0, 1), 1, 2, 0.2, 0.3, integration="event")
        cfg = HBConfig(2, 64, "analytic")
        d, f = solve_receptance(G, g, fn, cfg)
        self.assertGreater(f[0, 1].real, 0.0)
        np.testing.assert_allclose(d[[0, 2]], 0, atol=1e-14)
        np.testing.assert_allclose(d[1] + G[1] @ f[1], g[1], atol=1e-10)
        for invalid in (G[:2], G[:, :, :1], G + 1j, G * np.nan):
            with self.assertRaises(ValueError):
                solve_receptance(invalid, g, fn, cfg)
        with self.assertRaises(ValueError):
            solve_receptance(G, g, fn, cfg, initial=g[:2])
