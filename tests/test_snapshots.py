"""直接检验完整的物理残差，保留不精确的样本解。"""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from scipy import sparse

from nhp.fem.mistuning import WaveBasis
from nhp.fem.snapshots import SnapshotSpace
from research.mistuning import adaptive_sweep, full, reduction
from tests.test_wave_mistuning import direct, model


class SnapshotTests(unittest.TestCase):
    def test_shift_before_projecting_at_a_near_pole(self):
        space = SnapshotSpace([1], 1)
        space.append([1 + np.finfo(float).eps], [1])
        c, r = space.fit([1], projection=[[4 / 3]])
        self.assertLess(r[0], 1e-14)
        np.testing.assert_allclose(c, space.fit([1])[0], rtol=1e-14)

    def test_binary_scaling_preserves_small_pole_gap(self):
        eps = np.finfo(float).eps
        space = SnapshotSpace([3], 1)
        space.append([1 + eps], [1])
        c, _ = space.fit([1])
        self.assertAlmostEqual((eps * c[0, 0]).real, 3.0)

    def test_keep_solved_anchors_after_rank_truncation(self):
        space = SnapshotSpace([1, 0], 2)
        space.append([1, 0], [1, -1])
        space.append([1, 1e17], [0, 1e17])
        shifts = np.array([0, 1, 0])
        c, r = space.fit(shifts)
        self.assertGreater(r[0], 0.9)
        adaptive_sweep.retain_anchors(c, r, shifts, [0, 1], [0, 0])
        np.testing.assert_allclose(c, [[1, 0, 1], [0, 1, 0]], atol=1e-12)
        np.testing.assert_array_equal(r, 0)
        # A smaller fitted residual alone cannot justify changing a verified output.
        c[:] = 0.5
        adaptive_sweep.retain_anchors(c, r, shifts, [0, 1], [1e-8, 1e-9], preserve=True)
        np.testing.assert_array_equal(c, [[1, 0, 1], [0, 1, 0]])
        np.testing.assert_array_equal(r, [1e-8, 1e-9, 1e-8])

    def test_tiny_modal_force_can_hide_a_resonant_output(self):
        k = sparse.diags([4, 1], format="csr")
        eye = sparse.eye(2, format="csr")
        part = reduction.Sector(k, eye, k, eye, 0 * eye, np.array([1, 1e-7]), 1)
        v = np.eye(2, dtype=complex)[None]
        basis = WaveBasis.project([[4, 1]], v, k, part.force, 1)
        hz = np.array([0, 0.1, 1]) / (2 * np.pi)
        exact = 1e-7 / (1 + 0.01j - (2 * np.pi * hz) ** 2)
        with full.static_inverse(part, 1) as inverse, redirect_stdout(StringIO()):
            args = part, np.zeros(1), basis, v, inverse, hz
            coarse = adaptive_sweep.interpolate(*args, eo=0, check_all=True)
            self.assertLess(coarse["residual"].max(), 6e-7)
            self.assertLess(abs(coarse["tips"][-1, 0]), 0.02 * abs(exact[-1]))
            fine = adaptive_sweep.interpolate(*args, eo=0, tip_atol=1e-10, check_all=True)
            np.testing.assert_allclose(fine["tips"][:, 0], exact, atol=1e-10)
            self.assertLess(fine["tip_correction"].max(), 1e-10)
            with self.assertRaisesRegex(ArithmeticError, "tip correction"):
                adaptive_sweep.interpolate(*args, eo=0, tip_atol=1e-10, limit=1)

    def test_modal_check_survives_a_direction_lost_in_qr(self):
        k = sparse.diags([4.0, 1.0], format="csr")
        eye = sparse.eye(2, format="csr")
        part = reduction.Sector(k, eye, k, eye, 0 * eye, np.array([1, 1e-16]), 1)
        v = np.eye(2, dtype=complex)[None]
        basis = WaveBasis.project([[4, 1]], v, k, part.force, 1)
        hz = np.array([0, 0.1, 1]) / (2 * np.pi)
        with full.static_inverse(part, 1) as inverse, redirect_stdout(StringIO()):
            for warm in (False, True):
                result = adaptive_sweep.interpolate(
                    part,
                    np.zeros(1),
                    basis,
                    v,
                    inverse,
                    hz,
                    eo=0,
                    loss=1e-9,
                    tip_atol=1e-10,
                    warm=warm,
                    check_all=True,
                )
                self.assertIn(2, result["anchors"])
                self.assertLess(abs(result["tips"][-1, 0] + 1e-7j), 1e-10)

    def test_projected_objective_keeps_unweighted_residual(self):
        f = np.array([1, 1], complex)
        d = np.array([1, 0.98j])
        space = SnapshotSpace(f, 1)
        space.append(d, np.zeros_like(d))
        extra = np.array([[12.0, 0]])
        b = extra @ space.q[:, : space.rank]
        for projection, w in [(None, np.eye(2)), (b, np.vstack((np.eye(2), extra)))]:
            fit, r = space.fit([0], projection=projection)
            c = np.linalg.lstsq((w @ d)[:, None], w @ f, rcond=None)[0][0]
            self.assertAlmostEqual(fit[0, 0], c)
            self.assertAlmostEqual(r[0], np.linalg.norm(f - d * c) / np.linalg.norm(f))
        with self.assertRaises(ValueError):
            space.fit([0], projection=[[1, 2, 3]])

    def test_extended_balance_of_a_stiff_pair(self):
        # Stiff common wall with a small grounding spring on each mass.
        k = sparse.csr_matrix([[1e10 + 1, -1e10], [-1e10, 1e10 + 1]])
        eye = sparse.eye(2, format="csr")
        part = reduction.Sector(k, eye, k, eye, 0 * eye, np.ones(2), 0)
        v = np.array([[[1, 1], [1, -1]]], complex) / np.sqrt(2)
        basis = WaveBasis.project(np.array([[1, 2e10 + 1]]), v, k, part.force, 0)

        def inverse(r):
            self.assertEqual(r.dtype, np.complex128)
            return np.linalg.solve(k.toarray(), r)

        args = part, basis, v, inverse, np.zeros(1), 0, 0, 0.01
        if np.finfo(np.longdouble).eps >= np.finfo(float).eps:
            with self.assertRaisesRegex(ValueError, "wider"):
                full.balance(*args, modes=2, extended=True)
            return
        check = full.balance(*args, modes=2, tol=1e-8, extended=True, keep_state=True)
        self.assertTrue(check.converged, check.residuals)
        self.assertEqual(check.state.dtype, np.clongdouble)
        np.testing.assert_allclose(check.state, 1 / (1 + 0.01j), rtol=1e-8)
        err = full.action(part, np.zeros(1), 0.01, check.state, 0) - 1
        self.assertLess(np.linalg.norm(err), 2e-8)

    def test_small_discarded_direction_amplified_near_resonance(self):
        space = SnapshotSpace([1, 0], 1)
        space.append([1, 1e-15], [1, 0])
        near = 1 - 1e-12
        c, r = space.fit([0, near])
        self.assertEqual(space.rank, 1)
        self.assertLess(r[0], 1e-12)
        self.assertGreater(r[1], 9e-4)
        self.assertGreaterEqual(r[1], abs(c[0, 1]) * 1e-15)

    def test_reconstructed_states_and_exhausted_budget(self):
        s = model()
        delta = np.linspace(-0.1, 0.1, 5)
        basis, free = reduction.reduce(s, len(delta), steps=1, enrich=0)
        hz = np.linspace(0.32, 0.51, 51)
        ref = direct(s, delta, -2, hz, 0.01)
        with full.static_inverse(s, len(delta)) as inverse, redirect_stdout(StringIO()):
            args = s, delta, basis, free, inverse, hz
            for warm, weight in ((False, 0), (True, 0), (True, 10)):
                result = adaptive_sweep.interpolate(
                    *args, eo=-2, target=1e-10, tol=1e-9, check_all=True, warm=warm, weight=weight
                )
                np.testing.assert_allclose(result["tips"], ref, rtol=1e-8, atol=1e-10)
                self.assertLess(result["residual"].max(), 1e-9)
                self.assertLessEqual(len(result["anchors"]), 10)
            with self.assertRaisesRegex(ArithmeticError, "Unresolved"):
                adaptive_sweep.interpolate(*args, eo=2, limit=1)
            with self.assertRaises(ValueError):
                full.balance(
                    s, basis, free, inverse, delta, 2, 0.33, 0.01, initial=np.zeros((2, 6)), modes=1
                )

    def test_seed_both_physical_equations_off_grid(self):
        from research.mistuning import material_peak as peak

        part = model()
        d = np.zeros(5)
        basis, free = reduction.reduce(part, len(d), steps=1, enrich=0)
        with full.static_inverse(part, len(d)) as inverse, redirect_stdout(StringIO()):
            grid = adaptive_sweep.interpolate(
                part,
                d,
                basis,
                free,
                inverse,
                np.linspace(0.24, 0.48, 19),
                eo=peak.EO,
                loss=peak.LOSS,
                modes=free.shape[-1],
                keep_seeds=True,
                target=1e-9,
                tol=1e-8,
            )
            args = part, basis, free, inverse, None, 0.377
            ref = peak.tangent(*args, tol=1e-10)
            seeds = grid["seeds"]
            a, b = seeds(0.377)
            self.assertGreater(np.linalg.norm(b), 0)
            self.assertEqual(a.shape, b.shape)
            for initial in (seeds, lambda f: (0.95 * a, 1.05 * b)):
                y, dy, res = peak.tangent(*args, tol=1e-10, seeds=initial)
                self.assertLess(res, 1e-10)
                np.testing.assert_allclose(y, ref[0], rtol=1e-9)
                np.testing.assert_allclose(dy, ref[1], rtol=1e-9)
            with self.assertRaises(ValueError):
                seeds(-1)

    def test_inexact_anchors_and_nonhermitian_feedback(self):
        rng = np.random.default_rng(238)
        n = 35
        m = rng.normal(size=(n, n))
        m = m.T @ m + np.eye(n)
        a = rng.normal(size=(n, n))
        a = a.T @ a + np.eye(n) + 0.3j * rng.normal(size=(n, n))
        f = rng.normal(size=n) + 1j * rng.normal(size=n)
        shifts = np.linspace(0.32, 0.36, 51)
        space = SnapshotSpace(f, 6)
        vectors = []
        for i in [0, 50, 25, 4, 38, 16]:
            x = np.linalg.solve(a - shifts[i] * m, f) + 1e-6 * rng.normal(size=n)
            vectors.append(x)
            space.append(a @ x, m @ x)
        c, r = space.fit(shifts)
        y = np.stack(vectors, axis=1) @ c
        err = np.linalg.norm(f[:, None] - a @ y + (m @ y) * shifts, axis=0) / np.linalg.norm(f)
        np.testing.assert_allclose(r, err, atol=1e-12)
        self.assertGreater(r[0], 1e-7)
        space_2 = SnapshotSpace(f, 6)
        for i, x in zip([0, 50, 25, 4, 38, 16], vectors, strict=True):
            space_2.append(f + shifts[i] * (m @ x), m @ x)
        self.assertLess(space_2.fit(shifts)[1][0], 1e-12)

    def test_rank_deficiency_cannot_hide_a_resonance(self):
        space = SnapshotSpace([1, 1, 2], 2)
        for scale in (1, 2):
            v = scale * np.array([1.0, 1.0, 2.0])
            space.append(4 * v, v)
        self.assertEqual(space.rank, 1)
        c, r = space.fit([1, 4, 2j])
        np.testing.assert_allclose(r, [0, 1, 0], atol=1e-14)
        self.assertTrue(np.isfinite(c).all())
        with self.assertRaises(ValueError):
            space.append(v, v)

    def test_invalid_and_dependent_data(self):
        for f, capacity in (([0, 0], 2), ([1], 0), ([np.nan], 1), ([1], True)):
            with self.assertRaises(ValueError):
                SnapshotSpace(f, capacity)
        space = SnapshotSpace([1, 0], 5)
        with self.assertRaises(ValueError):
            space.fit([1])
        for mx in ([1], [np.inf, 1]):
            with self.assertRaises(ValueError):
                space.append([0, 1], mx)
        self.assertEqual((space.size, space.rank), (0, 1))
        space.append([0, 1], [1, 1])
        self.assertEqual(space.rank, 2)
        for bad in ([], [np.nan], [[1]]):
            with self.assertRaises(ValueError):
                space.fit(bad)
