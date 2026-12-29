"""One enriched port step, independent identities and event-contact comparisons."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import lu_factor, lu_solve

from nhp import HBConfig
from nhp.analysis import contact_cycle
from nhp.fem import ContactHarmonics
from nhp.forces import Cubic, Friction
from nhp.harmonic import predict_receptance
from nhp.timing import Timings
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_prediction import study


class PortPredictionTests(unittest.TestCase):
    def test_third_harmonic_with_complex_driving_and_cubic_feedback(self):
        # d=cos(theta). cos³ has amplitude 1/4 at h=3. The h=3 block of
        # 3 cos²(theta) δd is (3/2) δd₃ when other corrections are blocked.
        G = np.zeros((4, 1, 1), complex)
        G[3] = z = 0.2 + 0.1j
        g = np.array([[0], [1], [0], [0.05j]])
        for backend in ("analytic", "ad"):
            cfg = HBConfig(3, 32, backend)
            pred = predict_receptance(G, g, Cubic([0], 1), cfg, g[:2])
            self.assertIsNone(pred.tangent_error)
            self.assertIsNone(pred.refined)
            self.assertAlmostEqual(pred.retained_error, 0)
            self.assertAlmostEqual(pred.initial_error, 0.05)
            assert_allclose(pred.reaction[:, 0], [0, 0.75, 0, 0.25], atol=1e-14)
            assert_allclose(pred.frozen[3], 0.05j - z / 4)
            assert_allclose(pred.newton[3], (0.05j - z / 4) / (1 + 1.5 * z))
            self.assertGreater(pred.newton_error, 1e-6)
            self.assertLess(pred.newton_error, pred.frozen_error)

    def test_second_residual_uses_one_factor_and_the_original_cross_harmonic_tangent(self):
        G = np.zeros((4, 1, 1), complex)
        G[3] = z = -0.45 + 0.1j
        g = np.array([[0], [1], [0], [0.05j]])
        a = (0.05j - z / 4) / (1 + 1.5 * z)
        phase = np.exp(2j * np.pi * np.arange(64) / 64)
        y = (phase + a * phase**3).real
        f3 = np.vdot(phase**3, y**3) / 32
        expected = a - (a + z * f3 - 0.05j) / (1 + 1.5 * z)
        for backend in ("analytic", "ad"):
            cfg = HBConfig(3, 32, backend)
            timings = Timings()
            with (
                patch("nhp.harmonic.receptance.lu_factor", wraps=lu_factor) as factor,
                patch("nhp.harmonic.receptance.lu_solve", wraps=lu_solve) as solve,
            ):
                pred = predict_receptance(
                    G, g, Cubic([0], 1), cfg, g[:2], refine=True, timing_hook=timings
                )
            self.assertEqual(timings.summary()["port.tangent"][0], 1)
            self.assertEqual((factor.call_count, solve.call_count), (1, 2))
            assert_allclose(pred.newton[3], a)
            assert_allclose(pred.refined[3], expected)
            self.assertIsNone(pred.tangent_error)
            self.assertIsNotNone(pred.refined_error)

    def test_check_both_steps_on_a_short_contact_window(self):
        args = dict(
            nodes=4, orders=[3, 7], frequencies=[0.8], preloads=[-0.35], compare_starts=True
        )
        (row,) = study(**args, refine=True)
        self.assertTrue(row["solved_ok"] and row["warm_ok"])
        self.assertGreater(row["low_open_fraction"], 0.8)
        self.assertLess(row["refined_error"], row["newton_error"])
        self.assertEqual(row["warm_start"], "refined")
        self.assertLess(row["start_distance"], 1e-10)
        self.assertEqual(row["solved_factors"] + row["warm_factors"], 0)

    def test_new_harmonics_return_work_while_total_friction_loss_grows(self):
        (row,) = study(nodes=4, orders=[3, 7], frequencies=[0.7], preloads=[0.5])
        self.assertTrue(row["solved_ok"])
        self.assertLess(row["solved_harmonic_defect"], 1e-12)
        self.assertGreater(row["solved_loss"], row["low_loss"])
        self.assertLess(row["solved_added_work"], 0)
        self.assertAlmostEqual(
            row["solved_retained_work"] + row["solved_added_work"], row["solved_loss"]
        )
        self.assertAlmostEqual(
            row["solved_added_work"] + row["solved_added_normal"] + row["solved_added_damping"], 0
        )

    def test_singular_tangent_retains_frozen_step_and_reports_low_defect(self):
        G = np.array([[[-1 / 3]], [[0.0]]])
        cfg = HBConfig(1, 16, "ad")
        # At d₀=1, 1+G₀ F'₀=0. The input is intentionally off equilibrium.
        pred = predict_receptance(G, [[0], [0]], Cubic([0], 1), cfg, [[1]])
        self.assertIsNone(pred.newton)
        self.assertIsNone(pred.newton_error)
        self.assertTrue(pred.tangent_error)
        self.assertAlmostEqual(pred.retained_error, 2 / 3)
        self.assertAlmostEqual(pred.frozen_error, 1 / 3 - 1 / 81)
        assert_allclose(pred.frozen[:, 0], [1 / 3, 0])

    def test_parameter_prediction_is_one_step_and_rejects_a_singular_tangent(self):
        from nhp.harmonic import newton_seed

        cfg = HBConfig(1, 16, "analytic")
        # At d = 1 with R = d + d³ − 1, one Newton update is 3/4.
        g = np.array([[1.0], [0.0]])
        G = np.array([[[1.0]], [[0.0]]])
        result = newton_seed(G, g, Cubic([0], 1), cfg, g)
        assert_allclose(result[:, 0], [0.75, 0], atol=1e-14)
        G[0, 0, 0] = -1 / 3
        with self.assertRaises(ArithmeticError):
            newton_seed(G, g, Cubic([0], 1), cfg, g)
        for bad in [g[:1], g * 1j, g * np.nan]:
            with self.assertRaises(ValueError):
                newton_seed(G, g, Cubic([0], 1), cfg, bad)

    def test_invalid_states_and_blocked_response(self):
        cfg = HBConfig(2, 32, "analytic")
        g = np.array([[0.0], [1], [0.2j]])
        G = np.zeros((3, 1, 1))
        force = Cubic([0], 2)
        for bad in ([], g, g[:0], g[1:].ravel(), [[1j]], [[np.nan]], [[0, 0]]):
            with self.assertRaises(ValueError):
                predict_receptance(G, g, force, cfg, bad)
        pred = predict_receptance(G, g, force, cfg, g[:2])
        assert_array_equal(pred.frozen, g)
        assert_array_equal(pred.newton, g)
        self.assertEqual(pred.newton_error, 0)

    def test_coupled_force_rotation_and_residual_against_time_projection(self):
        G = np.zeros((4, 2, 2), complex)
        G[0] = [[0.15, -0.1], [-0.1, 0.2]]
        G[1:] = [[-0.3 + 0.2j, 0.05j], [0.05j, 0.2]]
        g = np.zeros((4, 2), complex)
        g[1] = [0.3j, 0.7 - 0.5j]
        d = np.array([[0.2, 0.1], [0.1j, 0.5 + 0.3j]])
        # Cubic on the second port induces motion on the unforced first port.
        law, cfg = Cubic([1], 1.4), HBConfig(3, 64, "analytic")
        pred = predict_receptance(G, g, law, cfg, d)
        phase = np.exp(0.57j * np.arange(4)[:, None])
        rotated = predict_receptance(G, g * phase, law, cfg, d * phase[:2])
        assert_allclose(rotated.newton, phase * pred.newton, atol=1e-14)
        assert_allclose(rotated.frozen, phase * pred.frozen, atol=1e-14)
        assert_array_equal(pred.newton[0].imag, 0)
        self.assertGreater(abs(pred.newton[3, 0]), 1e-4)
        phi = np.exp(2j * np.pi * np.outer(np.arange(64) / 64, np.arange(4)))
        for trial, error in ((pred.frozen, pred.frozen_error), (pred.newton, pred.newton_error)):
            y = (phi @ trial[:, 1]).real
            f = phi.conj().T @ (1.4 * y**3) / 32
            f[0] /= 2
            residual = trial + G[:, :, 1] * f[:, None] - g
            self.assertAlmostEqual(error, max(abs(residual.real).max(), abs(residual.imag).max()))

    def test_even_harmonic_changes_work_and_reuses_missing_blocks(self):
        solver = ContactHarmonics(*chain(4))
        law = Friction((0, 1), 2, 4, 0.5, 0.3, integration="event")
        b = np.zeros((8, 2), complex)
        b[1] = [1, -1j]
        low = solver.solve(0.7, b[:4], law, HBConfig(3, 128, "analytic"))
        d = low.displacement.copy()
        cfg = HBConfig(7, 128, "analytic")
        times = Timings()
        pred = solver.predict(0.7, b, law, cfg, d, timing_hook=times)
        self.assertEqual(times.summary()["contact.factor"][0], 4)
        self.assertEqual(times.summary()["port.tangent"][0], 1)
        self.assertNotIn("contact.recover", times.summary())
        other = solver.predict(0.7, b, law, HBConfig(7, 128, "ad"), d)
        assert_allclose(other.newton, pred.newton, atol=1e-12)
        assert_array_equal(d, low.displacement)
        self.assertLess(pred.retained_error, 1e-12)
        self.assertGreater(abs(pred.frozen[4, 0]), 10 * abs(pred.frozen[5, 0]))
        self.assertGreater(pred.frozen_error, pred.initial_error)
        self.assertLess(pred.newton_error, pred.initial_error)
        actual = solver.solve(0.7, b, law, cfg, initial=np.pad(d, ((0, 4), (0, 0))))
        self.assertEqual(solver.factorizations, 8)
        self.assertEqual(actual.factorizations, 0)
        loss = contact_cycle(law, actual.displacement).loss
        self.assertLess(contact_cycle(law, d).loss, 0.75 * loss)
        self.assertLess(abs(contact_cycle(law, pred.newton).loss / loss - 1), 0.01)

    def test_open_and_sticking_limits(self):
        solver = ContactHarmonics(*chain(4))
        b = np.zeros((6, 2), complex)
        b[1] = [1, -1j]
        for preload in (-1.0, 3.0):
            law = Friction((0, 1), 2, 4, preload, 0.3, integration="event")
            low = solver.solve(0.7, b[:4], law, HBConfig(3, 128, "analytic"))
            pred = solver.predict(0.7, b, law, HBConfig(5, 128, "analytic"), low.displacement)
            self.assertLess(pred.initial_error, 1e-12)
            self.assertLess(pred.newton_error, 1e-12)
            self.assertLess(abs(contact_cycle(law, pred.newton).loss), 1e-12)

    def test_highest_reference_failure_never_promotes_an_alternate_start(self):
        args = dict(
            nodes=4, orders=[3, 4, 7], frequencies=[0.7], preloads=[0.5], compare_starts=True
        )
        original = ContactHarmonics.solve

        def reject_padded(solver, w, b, *a, **kwargs):
            if len(b) == 8 and not kwargs["initial"][4:].any():
                raise ArithmeticError("missed requested reference")
            return original(solver, w, b, *a, **kwargs)

        with patch.object(ContactHarmonics, "solve", reject_padded):
            rows = list(study(**args))
        self.assertEqual([r["probe_factors"] for r in rows], [1, 3])
        self.assertEqual(rows[0]["solved_factors"], 0)
        self.assertEqual(rows[1]["solved_error"], "missed requested reference")
        self.assertTrue(rows[1]["warm_ok"])
        self.assertNotIn("start_distance", rows[1])
        self.assertTrue(all(not r["reference_ok"] and "reference_loss" not in r for r in rows))

    def test_prediction_failure_does_not_prevent_independent_correction(self):
        args = dict(nodes=4, orders=[3, 7], frequencies=[0.7], preloads=[0.5])
        with patch.object(ContactHarmonics, "predict", side_effect=ArithmeticError("probe")):
            (row,) = study(**args)
        self.assertEqual(row["prediction_error"], "probe")
        self.assertTrue(row["solved_ok"] and row["reference_ok"])
        self.assertNotIn("newton_distance", row)
        with patch.object(ContactHarmonics, "solve", side_effect=ArithmeticError("no root")):
            (row,) = study(**args)
        self.assertFalse(row["low_ok"] or row["reference_ok"])
        self.assertNotIn("probe_ms", row)
        for orders in ([3], [3, 3], [3, 1], [0, 2]):
            with self.assertRaises(ValueError):
                list(study(**(args | dict(orders=orders))))
