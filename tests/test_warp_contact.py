"""Regression checks on the sampled slider, active-history derivative and port solve."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from nhp import HBConfig
from nhp.forces import Friction
from nhp.harmonic.receptance import solve_receptance


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class WarpContactTests(unittest.TestCase):
    def setUp(self):
        from nhp.harmonic.warp_contact import WarpContact

        self.backend = WarpContact
        self.law = Friction((0, 1), 2, 4, 0.15, 0.3)
        self.cfg = HBConfig(3, 97, "analytic")
        self.g = np.zeros((4, 2), complex)
        self.g[1] = [0.72 + 0.18j, -0.17j]
        self.G = np.tile(0.05 * np.eye(2), (4, 1, 1)).astype(complex)
        self.G[1:] *= 1 - 0.3j

    def test_open_and_closed_history_and_snapshot(self):
        op = self.backend([self.law], self.cfg, device="cpu")
        q = self.g.copy()
        q[0, 1] = -1
        self.law.n0 = 2
        f, df = op.evaluate(q, self.g)
        target = np.zeros_like(q)
        target[0, 1] = -0.15
        np.testing.assert_allclose(f, target, atol=1e-14)
        np.testing.assert_array_equal(df, 0)
        x = 0.001 * self.g
        x[0, 0] = 12.0
        expected = x * [2, 4]
        # An all-stick offset centers the history, so adding a tangential DC shift is neutral.
        np.testing.assert_allclose(
            op.evaluate(x), op.evaluate(x - [12, 0] * np.eye(4, 1)), atol=1e-13
        )
        np.testing.assert_allclose(op.evaluate(x)[1:], expected[1:], atol=1e-13)

    def test_cross_coupled_ports_and_frozen_product(self):
        import warp as wp

        laws = [self.law, Friction((2, 3), 1.3, 2, 0.3, 0.5)]
        g = np.hstack([self.g, self.g * 0.9])
        G = np.tile(np.eye(4) * 0.04 + 0.003, (4, 1, 1)).astype(complex)
        G[1:] *= 1 - 0.3j
        direction = g[:, ::-1] * 0.1
        for device in ["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"]:
            with self.subTest(device=device):
                op = self.backend(laws, self.cfg, device=device)
                f, df = op.evaluate(g, direction)
                np.testing.assert_allclose(f, op.evaluate(g), atol=1e-13)
                step = 1e-6
                fd = (op.evaluate(g + step * direction) - op.evaluate(g - step * direction)) / (
                    2 * step
                )
                np.testing.assert_allclose(df, fd, rtol=1e-6, atol=1e-9)
                d, reaction = op.solve(G, g)
                np.testing.assert_allclose(reaction, op.evaluate(d), atol=1e-13)
                np.testing.assert_allclose(
                    d + np.einsum("hij,hj->hi", G, reaction), g, rtol=0, atol=2e-10
                )

    def test_no_dense_fallback_and_failed_gmres(self):
        args = self.G, self.g, self.law, self.cfg
        d, f = solve_receptance(*args)
        with patch("nhp.local.solve_lm", side_effect=AssertionError("dense fallback")):
            got = solve_receptance(*args, warp_device="cpu")
            np.testing.assert_allclose(got[0], d, atol=1e-10, rtol=0)
            np.testing.assert_allclose(got[1], f, atol=1e-10, rtol=0)
            with patch("nhp.harmonic.warp_contact.gmres", return_value=(1, 1.0, 1e-11)):
                with self.assertRaisesRegex(ArithmeticError, "GMRES"):
                    solve_receptance(*args, warp_device="cpu")

    def test_malformed_and_incompatible_options(self):
        for law in (
            Friction((0, 1), 1, 2, 3, 4, integration="event"),
            Friction((0, 1), 1, 2, 3, 4, a0=1),
            Friction((1, 0), 1, 2, 3, 4),
            Friction((0, 1), 1, 2, 3, -0.1),
        ):
            with self.assertRaises(ValueError):
                self.backend([law], self.cfg, device="cpu")
        op = self.backend([self.law], self.cfg, device="cpu")
        for invalid in (self.g[:-1], self.g + 1j, self.g * np.nan):
            with self.assertRaises(ValueError):
                op.evaluate(invalid)
        for options in (dict(krylov_order=0), dict(seed_order=2), dict(polish=True)):
            with self.assertRaises(ValueError):
                solve_receptance(self.G, self.g, self.law, self.cfg, warp_device="cpu", **options)
        with self.assertRaises(ValueError):
            op.solve(self.G + 1j, self.g)
        with self.assertRaises(ValueError):
            op.solve(self.G, self.g, max_err=0)
