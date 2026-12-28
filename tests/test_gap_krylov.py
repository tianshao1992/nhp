"""Full-band event stops in the Newton–GMRES port equation."""

import unittest
from unittest.mock import patch

import numpy as np

from nhp import HBConfig
from nhp.fem import ContactHarmonics, FEMatrices
from nhp.forces import DoubleGap, Gap
from nhp.harmonic import solve_receptance
from nhp.harmonic.receptance import _pairs, _PortEquation, predict_receptance


def inputs(h, n):
    w = np.arange(h + 1)
    g = np.zeros((h + 1, n), complex)
    g[1] = np.linspace(0.91, 1.0, n) - 0.1j
    g[0] = 0.02
    g[-1] += 0.02j
    z = 4 - 0.42 * w**2 + 0.15j * w
    G = (np.eye(n) + 0.12)[None, :, :] / z[:, None, None]
    return G, g, HBConfig(h, 4 * (h + 1), "analytic")


class EventStopTests(unittest.TestCase):
    def test_full_band_matches_direct_without_fallback_or_dense_moments(self):
        for h in (1, 19, 36):
            for law in (Gap, DoubleGap):
                with self.subTest(h=h, law=law):
                    G, g, c = inputs(h, 1)
                    f = law([0], 0.65, 1.5, integration="event")
                    d, r = solve_receptance(G, g, f, c, initial=0.9 * g, max_err=1e-12)
                    with (
                        patch("nhp.local.solve_lm", side_effect=AssertionError("fallback")),
                        patch(
                            "nhp.forces.analytic.gap.interval_matrix",
                            side_effect=AssertionError("dense integral"),
                        ),
                        patch(
                            "nhp.forces.analytic.gap._GapProjection._assemble",
                            side_effect=AssertionError("dense"),
                        ),
                    ):
                        x, y = solve_receptance(
                            G, g, f, c, initial=0.9 * g, max_err=1e-12, krylov_order=0
                        )
                    np.testing.assert_allclose(x, d, atol=4e-12, rtol=0)
                    np.testing.assert_allclose(y, r, atol=4e-12, rtol=0)
                    self.assertLess(abs(x + G[:, :, 0] * y - g).max(), 2e-12)
                    self.assertEqual(x[0, 0].imag, 0)

    def test_permuted_subset_and_coupled_three_port_prediction(self):
        G, g, c = inputs(17, 3)
        for cls in (Gap, DoubleGap):
            f = cls([2, 0], [0.52, 0.64], [1.4, 0.7], integration="event")
            d, r = solve_receptance(G, g, f, c, max_err=1e-12)
            x, y = solve_receptance(G, g, f, c, max_err=1e-12, krylov_order=3)
            np.testing.assert_allclose(x, d, atol=5e-12, rtol=0)
            np.testing.assert_allclose(y, r, atol=5e-12, rtol=0)
            np.testing.assert_array_equal(y[:, 1], 0)
            args = G, g, f, c, d[:5]
            ref = predict_receptance(*args, refine=True)
            fast = predict_receptance(*args, refine=True, krylov_order=2)
            self.assertIsNone(fast.tangent_error)
            for name in ("reaction", "frozen", "newton", "refined"):
                np.testing.assert_allclose(
                    getattr(fast, name), getattr(ref, name), atol=2e-11, rtol=0
                )

    def test_event_products_match_signed_local_tangents(self):
        from nhp.harmonic.contact_krylov import KrylovContact

        for h in (1, 7, 29):
            G, g, c = inputs(h, 3)
            v = np.random.default_rng(h).normal(size=(h + 1, 2, 3))
            for cls in (Gap, DoubleGap):
                f = cls([1, 2], [0.2, 0.3], [-0.8, 1.1], integration="event")
                for coeff in (g, np.zeros_like(g), np.roll(g, -1, axis=0).real):
                    q = _pairs(coeff)
                    eq = KrylovContact(G, g, f, c, 0, None)
                    ref = _PortEquation(G, g, f, c, True, None)
                    np.testing.assert_allclose(
                        eq.reaction(q), ref.reaction(q), atol=5e-14, rtol=1e-12
                    )
                    expected = ref.aft.get_jacobian()[0].numpy() @ v.ravel()
                    np.testing.assert_allclose(
                        eq.action.product(v).ravel(), expected, atol=4e-13, rtol=5e-13
                    )

    def test_finite_element_recovery_and_low_order_initialization(self):
        solver = ContactHarmonics(FEMatrices(K=[[4.0]], M=[[0.42]], C=[[0.15]]), [[1.0]], [[1.0]])
        c = HBConfig(15, 64, "analytic")
        b = np.zeros((16, 1), complex)
        b[1] = 3.4
        law = DoubleGap([0], 0.65, 1.5, integration="event")
        direct = solver.solve(1, b, law, c, max_err=1e-12)
        for atol in (None, 1e-10):
            out = solver.solve(
                1, b, law, c, krylov_order=2, seed_order=3, max_err=1e-12, port_atol=atol
            )
            np.testing.assert_allclose(out.x, direct.x, atol=5e-12, rtol=0)
            self.assertLess(out.residual, 1e-10)
            self.assertLess(out.field_residual, 1e-10)

    def test_unsupported_modes_and_failed_linear_correction(self):
        G, g, c = inputs(5, 1)
        f = Gap([0], 0.65, 1.5, integration="event")
        for law, config in ((Gap([0], 0.65, 1.5), c), (f, HBConfig(5, 32, "ad"))):
            with self.assertRaisesRegex(ValueError, "analytic event"):
                solve_receptance(G, g, law, config, krylov_order=0)
        with patch("nhp.harmonic.contact_krylov.gmres", return_value=(None, 1)):
            with self.assertRaisesRegex(ArithmeticError, "GMRES"):
                solve_receptance(G, g, f, c, krylov_order=0)

    def test_singular_low_order_is_not_a_failed_full_solution(self):
        # Truncation to q=1 leaves permanent contact. With G1=-1, k=1
        # this preconditioner is singular while the H=3 tangent is not.
        G = np.zeros((4, 1, 1), complex)
        G[1, 0, 0] = -1
        x = np.array([[0.8], [0], [0.6], [0]], complex)
        g = x.copy()
        g[1] = 0.01 - 0.01j
        cfg = HBConfig(3, 16, "analytic")
        for law in (Gap, DoubleGap):
            args = G, g, law([0], 0.5, 1.0, integration="event"), cfg
            ref = solve_receptance(*args, initial=x, max_err=1e-12)
            free = solve_receptance(*args, initial=x, krylov_order=0, max_err=1e-12)
            np.testing.assert_allclose(free, ref, rtol=0, atol=2e-11)
            with self.assertRaisesRegex(np.linalg.LinAlgError, "Singular low-order"):
                solve_receptance(*args, initial=x, krylov_order=1)
            diagnostic = predict_receptance(*args, x[:3], refine=True, krylov_order=1)
            self.assertIn("Singular low-order", diagnostic.tangent_error)
            self.assertIsNone(diagnostic.newton)
            self.assertAlmostEqual(diagnostic.frozen_error, 0.00942311260949, places=12)

    def test_custom_dense_law_cannot_change_the_preconditioner_alone(self):
        G, g, c = inputs(5, 1)
        f = Gap([0], 0.65, 1.5, integration="event")
        f.prepare_analytic = lambda *args: None
        with self.assertRaisesRegex(ValueError, "analytic event"):
            solve_receptance(G, g, f, c, krylov_order=1)

    def test_many_windows_fold_into_one_spectrum_per_stop(self):
        from nhp.forces.analytic.gap import prepare_double_gap
        from nhp.forces.analytic.gap_action import GapAction

        h = 39
        pairs = np.zeros((h + 1, 2, 1))
        pairs[h, 0, 0] = 1.0
        v = np.random.default_rng(95).normal(size=pairs.shape)
        for gap in (0.0, 0.51, 1.1):
            law = DoubleGap([0], gap, 1.5, integration="event")
            action = GapAction(law, pairs)
            self.assertLessEqual(len(action.channels[0].actions), 2)
            ref = prepare_double_gap(law, pairs, None)
            np.testing.assert_allclose(action.force, ref.force, atol=3e-13, rtol=0)
            np.testing.assert_allclose(
                action.product(v).ravel(),
                ref.jacobian[:, : v.size] @ v.ravel(),
                atol=3e-13,
                rtol=1e-13,
            )
        pairs.fill(0)
        law = DoubleGap([0], 0, 1.5, integration="event")
        expected = v * 1.5
        expected[0, 1] = 0
        np.testing.assert_array_equal(GapAction(law, pairs).product(v), expected)
