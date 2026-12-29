"""Fixed-frequency contact reduction vs full Newton and independent linear solutions."""

import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, NewtonSolver
from nhp.fem import FEMatrices
from nhp.fem.contact_harmonics import ContactHarmonics
from nhp.forces import Cubic, DoubleGap, Friction
from nhp.timing import Timings


class ContactHarmonicsTests(unittest.TestCase):
    def test_krylov_keeps_all_modes_and_rechecks_the_field(self):
        b = np.pad(self.b, ((0, 16), (0, 0)))
        b[16] = [0.025j, -0.04]
        cfg = HBConfig(19, 128, "analytic")
        dense = self.solver.solve(1.4, b, self.law, cfg, max_err=1e-12)
        old = self.solver.solve(1.4, self.b, self.law, self.cfg)
        seed = np.pad(old.displacement, ((0, 16), (0, 0)))
        for order in (0, 3):
            timing = Timings()
            with patch("nhp.local.solve_lm", side_effect=AssertionError("dense fallback")):
                result = self.solver.solve(
                    1.4,
                    b,
                    self.law,
                    cfg,
                    initial=seed,
                    max_err=1e-12,
                    krylov_order=order,
                    timing_hook=timing,
                )
            np.testing.assert_allclose(result.x, dense.x, atol=1e-11, rtol=0)
            np.testing.assert_allclose(result.reaction, dense.reaction, atol=1e-10, rtol=0)
            self.assertEqual(result.factorizations, 0)
            self.assertLess(result.field_residual, 1e-8)
            self.assertGreater(timing.summary()["port.product"][0], 0)
            self.assertEqual("port.precondition" in timing.summary(), bool(order))

    def test_krylov_probe_freezes_the_first_tangent_and_rejects_linear_failure(self):
        args = 1.4, self.b, self.law, self.cfg
        lower = self.solver.solve(*args).displacement[:2]
        full = self.solver.predict(*args, lower, refine=True)
        fast = self.solver.predict(*args, lower, refine=True, krylov_order=1)
        np.testing.assert_allclose(fast.newton, full.newton, rtol=0, atol=1e-10)
        np.testing.assert_allclose(fast.refined, full.refined, rtol=0, atol=1e-10)
        with patch("nhp.harmonic.contact_krylov.gmres", return_value=(None, 1)):
            with self.assertRaisesRegex(ArithmeticError, "GMRES"):
                self.solver.solve(*args, krylov_order=1)
            stalled = self.solver.predict(*args, lower, refine=True, krylov_order=1)
            self.assertIsNone(stalled.refined)
            self.assertIn("GMRES", stalled.tangent_error)
        for invalid in (-1, True, 3, 1.5):
            with self.assertRaisesRegex(ValueError, "krylov_order"):
                self.solver.solve(*args, krylov_order=invalid)
        with self.assertRaisesRegex(ValueError, "analytic event"):
            self.solver.solve(1.4, self.b, self.law, HBConfig(3, 128, "ad"), krylov_order=1)

    def test_recover_an_arc_equilibrium_without_iterating(self):
        law = Friction((0, 1), 2, 4, 0.15, 0.3, integration="event")
        for backend in ("ad", "analytic"):
            cfg = HBConfig(3, 128, backend)
            base = self.solver.solve(1.4, self.b, law, cfg, port_atol=1e-9)
            with patch(
                "nhp.fem.contact_harmonics.solve_receptance", side_effect=AssertionError("LM")
            ):
                out = self.solver.recover(1.4, self.b, law, cfg, base.displacement)
                np.testing.assert_array_equal(out.displacement, base.displacement)
                np.testing.assert_allclose(out.x, base.x, atol=1e-13, rtol=0)
                self.assertLess(out.field_residual, 1e-8)
                self.assertEqual(out.factorizations, 0)
                with self.assertRaisesRegex(ArithmeticError, "mismatch"):
                    self.solver.recover(1.4, self.b, law, cfg, base.displacement + 1e-5)
                with self.assertRaisesRegex(ValueError, "DC"):
                    self.solver.recover(1.4, self.b, law, cfg, base.displacement + 1j)

    def test_tiny_load_requires_relative_field_balance(self):
        # Z₁=1 and F(x)=x, so x=b/2. A zero port guess reconstructs x=b.
        solver = ContactHarmonics(FEMatrices(K=[[2.0]], M=[[1.0]]), [[1.0]], [[1.0]])
        law = DoubleGap([0], 0.0, 1.0)
        for backend in ("ad", "analytic"):
            config = HBConfig(1, 32, backend)
            for amplitude in (1e-100, 1e-175):
                b = np.array([[0.0], [amplitude]])
                with self.assertRaisesRegex(ArithmeticError, "independent force"):
                    solver.recover(1.0, b, law, config, 0 * b)
                out = solver.recover(1.0, b, law, config, b / 2)
                self.assertLess(abs(2 * out.x[1, 0] / amplitude - 1), 1e-12)
                self.assertLess(out.field_residual, 1e-12)

    def test_near_resonance_gap_recovers_discrete_contact_branch(self):
        # With the stored binary64 mass, (K - 100 M)/h is exactly 11/16.
        h = 2.0**-49
        solver = ContactHarmonics(FEMatrices(K=[[10 + h]], M=[[0.1]]), [[1]], [[1]])
        b = np.array([[0.0], [h]])
        args = (10, b, DoubleGap([0], 1.25, 64 * h), HBConfig(1, 32, "analytic"))
        # Only the two cosine extrema touch. (11/16)A + 8(A - 5/4) = 1.
        amplitude = 176 / 139
        self.assertGreater(amplitude, 1.25)
        self.assertLess(amplitude * np.cos(np.pi / 16), 1.25)
        result = solver.solve(*args)
        self.assertAlmostEqual(result.x[1, 0].real, amplitude, places=11)
        self.assertAlmostEqual(result.reaction[1, 0].real / h, 18 / 139, places=11)
        self.assertLess(result.residual, 1e-10)
        replay = solver.recover(*args, amplitude * (b / h))
        self.assertLess(replay.field_residual, 1e-10)
        with self.assertRaises(ArithmeticError):
            solver.recover(*args, b / h)

    def test_independent_dynamic_check_on_both_sides_of_residual_threshold(self):
        # Deliberately inject old response columns computed from rounded 100*M.
        # At m=31250000 the original pencil defect is exactly 1e-8 of the load.
        for m in (31_249_999, 31_250_000, 31_250_001):
            h = m * 2.0**-49
            solver = ContactHarmonics(FEMatrices(K=[[10 + h]], M=[[0.1]]), [[1]], [[1]])
            b = np.array([[0.0], [h]])
            args = (10, b, DoubleGap([0], 1.25, 64 * h), HBConfig(1, 32, "analytic"))
            old = [np.ones((1, 2)) / (10 + h), np.ones((1, 2)) / h]
            with patch.object(solver, "_responses", return_value=old):
                for call in (solver.solve, lambda *a: solver.recover(*a, b / h)):
                    if m < 31_250_000:
                        with self.assertRaisesRegex(ArithmeticError, "Full harmonic residual"):
                            call(*args)
                    else:
                        result = call(*args)
                        self.assertAlmostEqual(result.residual * m, 5 / 16, places=14)
                        self.assertEqual(result.residual, result.field_residual)

    def test_damped_detuning_keeps_frequency_square_and_both_quadratures(self):
        nu, mass, damping = 1.3, 0.1, 2.0**-55
        k = np.nextafter(nu**2 * mass, np.inf)
        fe = FEMatrices(K=[[k]], M=[[mass]], C=[[damping]])
        solver = ContactHarmonics(fe, [[1]], [[1]])
        b = np.array([[0.0], [damping * (0.5 - 0.25j)]])
        real = Fraction(k) - Fraction(nu) ** 2 * Fraction(mass)
        expected = b[1, 0] / complex(float(real), nu * damping)
        self.assertLess(abs(expected), 1.0)
        out = solver.solve(nu, b, DoubleGap([0], 1.0, 1.0), HBConfig(1, 32, "analytic"))
        self.assertLess(abs(out.x[1, 0] - expected), 1e-14)
        self.assertLess(out.residual, 1e-14)

    def test_balance_replays_cancelled_port_and_load_maps(self):
        fe = FEMatrices(K=[[2.0]], M=[[1.0]])
        solver = ContactHarmonics(fe, np.ones((1, 3)), np.ones((1, 3)))
        # Lb = 2 - i, VF = 1 - i. Both matvecs alone would appear to vanish.
        big = 2.0**55 * (1 + 1j)
        b = np.array([[big, 2 - 1j, -big]])
        f = np.array([[big, 1 - 1j, -big]])
        x = np.zeros((1, 1), complex)
        self.assertAlmostEqual(solver._balance([1.0], x, f, b, 1e-8), 1 / np.sqrt(5))
        x[0, 0] = 1
        self.assertEqual(solver._balance([1.0], x, f, b, 1e-8), 0.0)

    def test_large_load_does_not_mask_field_error(self):
        # A well-balanced large second load must not hide the smaller first defect.
        solver = ContactHarmonics(
            FEMatrices(K=2 * np.eye(2), M=np.eye(2)), [[1.0], [0.0]], np.eye(2)
        )
        b = np.array([[0.0, 0.0], [1e150, 1e160]])
        law = DoubleGap([0], 0.0, 1.0)
        config = HBConfig(1, 32, "analytic")
        with self.assertRaisesRegex(ArithmeticError, "independent force"):
            solver.recover(1.0, b, law, config, np.zeros((2, 1)), max_err=2e150, rtol=1e-12)

    def test_profile_separates_cold_response_and_exact_state_reuse(self):
        from research.sparse_solvers.contact_harmonics import study

        rows = list(
            study(
                frequencies=[1.4],
                amplitudes=[1.0],
                skip_full=True,
                compare_states=True,
                profile=True,
            )
        )
        self.assertEqual(len(rows), 24)
        stages = ("responses", "project", "interface", "recover", "recheck", "balance")
        for row in rows:
            self.assertTrue(row["passed"])
            self.assertEqual(row["factor_calls"], row["factorizations"])
            self.assertGreater(row["tangent_calls"], 0)
            self.assertGreater(row["force_calls"], 0)
            self.assertEqual(
                row["force_calls"], row["project_force_calls"] + row["reuse_force_calls"]
            )
            self.assertLessEqual(sum(row[key + "_ms"] for key in stages), row["total_ms"])
            self.assertLessEqual(row["factor_ms"], row["responses_ms"])
            if not row["reuse_state"]:
                self.assertEqual(row["hit_calls"], 0)
        self.assertTrue(any(r["hit_calls"] for r in rows))
        self.assertTrue(any(0 < r["open_fraction"] < 1 and r["sliding_fraction"] > 0 for r in rows))
        self.assertEqual(sum(r["port_difference"] is not None for r in rows), 18)

    def test_reuse_is_local_to_one_solve_and_preserves_both_derivative_paths(self):
        for backend in ("analytic", "ad"):
            cfg = HBConfig(3, 128, backend)
            for preload in (0.15, 3.0):
                law = Friction((0, 1), 2, 4, preload, 0.3, integration="event")
                baseline = self.solver.solve(1.4, self.b, law, cfg)
                timings = Timings()
                result = self.solver.solve(
                    1.4, self.b, law, cfg, reuse_state=True, timing_hook=timings
                )
                np.testing.assert_allclose(result.x, baseline.x, rtol=1e-12, atol=1e-13)
                np.testing.assert_allclose(
                    result.reaction, baseline.reaction, rtol=1e-12, atol=1e-13
                )
                self.assertLess(result.residual, 1e-10)
                self.assertEqual(timings.summary()["contact.recheck"][0], 1)
                self.assertNotIn("contact.factor", timings.summary())

    def test_benchmark_pairs_even_without_dense_reference(self):
        from research.sparse_solvers.contact_harmonics import study

        rows = list(study(frequencies=[1.4], amplitudes=[1.0], skip_full=True))
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(row["passed"] and row["full_error"] is None for row in rows))
        for trial in (0, 1):
            pairs = [r for r in rows if r["trial"] == trial]
            self.assertEqual([r["reuse"] for r in pairs[:3]], [trial == 0] * 3)
            self.assertTrue(all(r["port_difference"] <= 1e-10 for r in pairs[3:]))
            for reuse, count in [(False, 12), (True, 4)]:
                self.assertEqual(
                    sum(r["factorizations"] for r in pairs if r["reuse"] == reuse), count
                )

    def setUp(self):
        self.fe = FEMatrices(
            K=[[6, 0.4, -1], [0.4, 9, -0.5], [-1, -0.5, 7]],
            M=np.diag([1.0, 1.2, 1.1]),
            C=np.diag([0.1, 0.2, 0.3]),
        )
        self.v = np.array([[1.0, 0], [0, 1], [-1, 0]])
        self.loads = csr_matrix(np.eye(3, 2))
        self.b = np.zeros((4, 2), complex)
        self.b[1] = [1, -1j]
        self.cfg = HBConfig(3, 128, "analytic")
        self.law = Friction((0, 1), 2, 4, 0.15, 0.3, integration="event")
        self.solver = ContactHarmonics(self.fe, self.v, self.loads)

    def test_relative_contact_matches_full_newton_with_both_derivatives(self):
        # q₀ = x₀ − x₂. Full Newton uses all three coordinates without condensation.
        t = np.eye(3)
        t[0, 2] = 1
        load = HarmonicLoad([0, 1, 2], cosine=[1, 0, 1], sine=[0, 1, 0])
        hb = HarmonicBalance(self.fe.project(t).to_model(), load, self.law, self.cfg)
        q = NewtonSolver(hb, max_err=1e-11).solve_w_X(1.4).numpy().reshape(4, 2, 3)
        expected = (q[:, 0] - 1j * q[:, 1]) @ t.T
        for backend, factorizations in [("analytic", 4), ("ad", 0)]:
            res = self.solver.solve(1.4, self.b, self.law, HBConfig(3, 128, backend))
            self.assertEqual(res.factorizations, factorizations)
            np.testing.assert_allclose(res.x, expected, atol=1e-10)
            np.testing.assert_allclose(res.displacement, expected @ self.v, atol=1e-10)
            self.assertLess(res.residual, 1e-10)
            self.assertLess(res.mismatch, 1e-10)
            self.assertGreater(abs(res.reaction[0, 1]), 1e-5)
            np.testing.assert_array_equal(res.x[0].imag, 0.0)

    def test_reuse_only_exact_frequencies_and_evict_within_budget(self):
        budget = 4 * 16 * 3 * 4
        solver = ContactHarmonics(self.fe, self.v, self.loads, cache_bytes=budget)
        with patch("nhp.fem.contact_harmonics.splu", wraps=splu) as factor:

            def count(w, b, preload):
                law = Friction((0, 1), 2, 4, preload, 0.3, integration="event")
                result = solver.solve(w, b, law, self.cfg)
                self.assertEqual(solver.cached_bytes, budget)
                return result.factorizations

            self.assertEqual(count(1, self.b, 0.15), 4)
            self.assertEqual(count(1, self.b / 2, 3.0), 0)
            self.assertEqual(count(0.5, self.b, -1.0), 2)  # reuse ν=0 and ν=1
            self.assertEqual(count(np.nextafter(0.5, 1.0), self.b, -1.0), 3)
            self.assertEqual(solver.factorizations, 9)
            self.assertEqual(factor.call_count, 9)
            solver.clear()
            self.assertEqual(solver.cached_bytes, 0)
            self.assertEqual(count(1, self.b, -1.0), 4)
            small = ContactHarmonics(self.fe, self.v, self.loads, cache_bytes=budget - 1)
            with self.assertRaises(MemoryError):
                small.solve(1, self.b, self.law, self.cfg)
            self.assertEqual(factor.call_count, 13)

    def test_snapshot_and_arbitrary_load_harmonics(self):
        self.b[0] = [-0.1, 0.2]
        self.b[3] = [0.5 + 0.3j, 0.4j]
        expected = []
        for h, b in enumerate(self.b):
            z = self.fe.K - h**2 * self.fe.M + 1j * h * self.fe.C
            expected.append(np.linalg.solve(z.toarray(), self.loads @ b))
        ports = self.v.copy()
        self.fe.K.data[:] = 0
        self.v[:] = 0
        self.loads.data[:] = 0
        result = self.solver.solve(1, self.b, Cubic([0], 0), self.cfg)
        np.testing.assert_allclose(result.x, expected, atol=1e-12)
        np.testing.assert_allclose(result.displacement, expected @ ports, atol=1e-12)

    def test_recompute_contact_force_from_recovered_displacement(self):
        # A stale zero reaction satisfies linear reconstruction but violates contact.
        stale = np.zeros_like(self.b)
        with patch("nhp.fem.contact_harmonics.solve_receptance", return_value=(stale, stale)):
            for reuse in (False, True):
                with self.assertRaisesRegex(ArithmeticError, "residual"):
                    self.solver.solve(1, self.b, self.law, self.cfg, reuse_state=reuse)
            with self.assertRaisesRegex(ArithmeticError, "Port mismatch"):
                self.solver.solve(1, self.b, self.law, self.cfg, port_atol=1e-10)
            with self.assertRaisesRegex(ArithmeticError, "Port residual"):
                self.solver.solve(1, self.b, self.law, self.cfg, port_atol=1.0)

    def test_preserve_relative_motion_below_one_ulp_of_common_motion(self):
        # Z₁=I, VᵀV=2I. Two normal coordinates round to the same 1.5 in float64.
        fe = FEMatrices(K=2 * np.eye(4), M=np.eye(4))
        v = np.vstack([np.eye(2), -np.eye(2)])
        solver = ContactHarmonics(fe, v, np.eye(4))
        k = 2.0**54
        b = np.array([[0, 0, 0, 0], [0, 2, 0, 1]])
        law = Friction((0, 1), 1, k, 2, 1, integration="event")
        for backend in ("analytic", "ad"):
            cfg = HBConfig(1, 128, backend)
            with self.assertRaisesRegex(ArithmeticError, "Full harmonic residual"):
                solver.solve(1, b, law, cfg)
            out = solver.solve(1, b, law, cfg, port_atol=1e-13)
            self.assertEqual(out.factorizations, 0)
            self.assertEqual((out.x @ v)[1, 1].real, 0.0)
            self.assertAlmostEqual(k * out.displacement[1, 1], 0.5, places=12)
            self.assertAlmostEqual(out.reaction[1, 1], 0.5, places=12)
            self.assertAlmostEqual(out.reaction_gap, 0.5, places=12)
            self.assertAlmostEqual(out.field_residual, 1 / np.sqrt(10), places=12)
            self.assertLess(max(out.residual, out.mismatch, out.port_error), 1e-13)

    def test_mixed_force_is_reprojected_before_full_balance(self):
        args = (1.4, self.b, self.law, self.cfg)
        for tol in (0, -1, float("nan"), float("inf"), True):
            with self.assertRaisesRegex(ValueError, "port_atol"):
                self.solver.solve(*args, port_atol=tol)
        field = self.solver.solve(*args)
        mixed = self.solver.solve(*args, port_atol=1e-11)
        self.assertIsNone(field.port_error)
        self.assertEqual(field.field_residual, field.residual)
        self.assertEqual(mixed.field_residual, field.residual)
        np.testing.assert_allclose(mixed.x, field.x, atol=1e-13)
        # Correct d, incorrect recovered x. Even a loose compatibility threshold
        # cannot excuse a force-equilibrium violation.
        stale = mixed.displacement, np.zeros_like(self.b)
        with patch("nhp.fem.contact_harmonics.solve_receptance", return_value=stale):
            with self.assertRaisesRegex(ArithmeticError, "Full harmonic residual"):
                self.solver.solve(*args, port_atol=1.0)

    def test_reject_invalid_inputs_and_singular_block(self):
        for v in (self.v[0], self.v[:2], self.v[:, :0], self.v * np.nan, self.v + 1j):
            with self.assertRaises(ValueError):
                ContactHarmonics(self.fe, v, self.loads)
        for b in (self.b[:2], self.b + 1j, self.b * np.nan):
            with self.assertRaises(ValueError):
                self.solver.solve(1, b, self.law, self.cfg)
        with self.assertRaises(ValueError):
            self.solver.solve(0, self.b, self.law, self.cfg)
        singular = FEMatrices(M=np.eye(3), K=np.eye(3))
        with self.assertRaisesRegex(np.linalg.LinAlgError, "ν=1"):
            ContactHarmonics(singular, self.v, self.loads).solve(1, self.b, self.law, self.cfg)
