"""固定频率的独立对照 / Same contact, full KCM and condensed flexibility."""

import unittest
from math import pi
from unittest.mock import patch

import numpy as np
import torch

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver
from nhp.forces import Cubic, Friction
from nhp.forces.analytic.friction import prepare
from nhp.harmonic import solve_receptance
from nhp.timing import Timings


class ReceptanceTests(unittest.TestCase):
    def test_full_period_uses_only_the_normal_increment_at_large_preload(self):
        law = Friction((0, 1), 2, 1, 1e6, 0.3, integration="event")
        x = np.zeros((20, 2, 2))
        x[0, 0, 1] = 1e-14  # Below one ULP of the preload.
        for free in (False, True):
            state = prepare(law, x, None, matrix_free=free)
            np.testing.assert_array_equal(state.force, x)
        np.testing.assert_array_equal(law.project_fourier(torch.tensor(x)), x)
        g = np.zeros((20, 2))
        for q in (None, 0, 3):
            d, f = solve_receptance(
                np.tile(np.eye(2), (20, 1, 1)),
                g,
                law,
                HBConfig(19, 128, "analytic"),
                max_err=5e-14,
                krylov_order=q,
            )
            np.testing.assert_array_equal(d, g)
            np.testing.assert_array_equal(f, g)

    def test_zero_friction_has_no_shear_tangent_but_a_sliding_mu_derivative(self):
        law = Friction((0, 1), 2, 1, 1, 0, integration="event")
        x = np.zeros((4, 2, 2))
        v = x.copy()
        v[1, 0, 0] = 1
        for free in (False, True):
            state = prepare(law, x, None, matrix_free=free)
            np.testing.assert_array_equal(state.product(v), x)
            if not free:
                np.testing.assert_array_equal(state.jacobian[:, : x.size] @ v.ravel(), x.ravel())
        _, jv = torch.autograd.functional.jvp(law.project_fourier, torch.tensor(x), torch.tensor(v))
        np.testing.assert_array_equal(jv, x)
        # x = cos θ. For μ→0+, T/μ tends to −sign(sin θ) at unit normal force.
        sliding = prepare(law, v, None)
        self.assertAlmostEqual(sliding.jacobian[6, -1], -4 / pi)
        G, g = np.zeros((4, 2, 2)), np.zeros((4, 2))
        G[1, 0, 0], g[1, 0] = -0.5, 1.0
        for q in (None, 0, 1):
            d, _ = solve_receptance(
                G, g, law, HBConfig(3, 64, "analytic"), initial=0 * g, krylov_order=q
            )
            np.testing.assert_allclose(d, g, atol=1e-14)

    def test_gmres_absolute_floor_must_not_swallow_a_required_update(self):
        law = Friction((0, 1), 2, 1, -1, 0.3, integration="event")
        g = np.zeros((2, 2))
        g[1, 0] = 5e-17
        d, _ = solve_receptance(
            np.zeros((2, 2, 2)),
            g,
            law,
            HBConfig(1, 32, "analytic"),
            initial=0 * g,
            max_err=1e-18,
            krylov_order=0,
        )
        np.testing.assert_allclose(d, g, atol=1e-18, rtol=0)

    def test_low_order_seed_retains_high_order_driving_and_validates_options(self):
        g = np.array([[0.0], [0.8], [0.1j], [0.02]])
        G = np.full((4, 1, 1), 0.2)
        force = Cubic([0], 1.2)
        for backend in ("analytic", "ad"):
            cfg = HBConfig(3, 32, backend)
            d, f = solve_receptance(G, g, force, cfg, seed_order=1)
            ref, _ = solve_receptance(G, g, force, cfg)
            np.testing.assert_allclose(d, ref, atol=1e-10)
            np.testing.assert_allclose(d + 0.2 * f, g, atol=1e-10)
        for bad in (0, 3, 4, True, 1.5):
            with self.assertRaises(ValueError):
                solve_receptance(G, g, force, cfg, seed_order=bad)
        with self.assertRaises(ValueError):
            solve_receptance(G, g, force, cfg, initial=g, seed_order=1)

    def test_reuse_exact_state_only_with_mutable_lm_buffer(self):
        def callbacks(residual, jacobian, x, **kwargs):
            original = residual(x)
            tangent = jacobian(x)
            np.testing.assert_array_equal(tangent, jacobian(x))
            first = x[2]
            x[2] = np.nextafter(first, np.inf)
            jacobian(x)
            x[2] = first
            np.testing.assert_array_equal(original, residual(x))
            return x

        for backend in ("analytic", "ad"):
            timings = Timings()
            with patch("nhp.local.solve_lm", side_effect=callbacks):
                solve_receptance(
                    np.ones((2, 1, 1)),
                    np.array([[0.0], [1.0]]),
                    Cubic([0], 2.0),
                    HBConfig(1, 16, backend),
                    reuse_state=True,
                    timing_hook=timings,
                )
            stages = timings.summary()
            self.assertEqual(stages["port.force"][0], 3)
            self.assertEqual(stages["port.hit"][0], 3)
            self.assertEqual(stages["port.tangent"][0], 3)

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
