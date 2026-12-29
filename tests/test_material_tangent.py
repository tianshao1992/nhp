"""热态材料扰动 / Synthetic static derivatives and wave solves, no archive needed."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from scipy import sparse
from scipy.optimize import root

from nhp.fem.mistuning import WaveBasis, sweep
from research.mistuning import aero, full, material_peak, static_interface
from research.mistuning import material_layout as layout
from research.mistuning import material_projection as projection
from research.mistuning import material_tangent as mt
from research.mistuning import rotor_material as rm
from research.mistuning import rotor_rebalance as rr
from research.mistuning.reduction import Sector
from research.mistuning.spin_batch import Tangent, equilibrium


def tetra(young):
    def rule(x, cells):
        g = np.vstack((-np.ones(3), np.eye(3)))
        yield cells, g[None, None], np.full((1, 1), 1 / 6)

    x = np.vstack((np.zeros(3), np.eye(3)))
    return Tangent(x, np.arange(4)[None], young=young, poisson=0.27, law="log", quadrature=rule)


class TangentTests(unittest.TestCase):
    def test_swap_order_and_partition(self):
        d = np.array([0.01, 0.01, -0.02, 0.03])
        pairs, rows = layout.peak_gradient.exchanges(d)
        np.testing.assert_array_equal(pairs, [[0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
        for (i, j), row in zip(pairs, rows, strict=True):
            self.assertEqual((row[i], row[j]), (d[j], d[i]))
            np.testing.assert_array_equal(np.sort(row), np.sort(d))
        self.assertEqual(layout.peak_gradient.exchanges(d[:2])[0].shape, (0, 2))

    def test_replaced_modes_span_translated_loads(self):
        n, size, rank = 6, 8, 5
        rng = np.random.default_rng(123)
        t0 = sparse.eye(size + 1, size, format="csr")
        t1 = sparse.csr_matrix(([1.0], ([size], [0])), shape=t0.shape)
        k = sparse.diags(np.arange(2.0, size + 3), format="csr")
        m = sparse.eye(size + 1, format="csr")
        part = Sector(k, m, k, t0, t1, np.ones(size + 1), 0)
        free = np.tile(np.eye(size, rank, dtype=complex), (n, 1, 1))
        free[:, 0, 0] = 1 / np.sqrt(2)
        a = rng.normal(size=(n, size + 1, size + 1))
        changes = a + a.transpose(0, 2, 1)
        with static_interface.inverse(part, n) as solve:
            directions = projection.directions(part, free, changes, rr.EO, solve)
            basis, updated = projection.enrich(part, free, directions)
            shifted = projection.directions(part, free, np.roll(changes, 2, axis=0), rr.EO, solve)
            with self.assertRaises(ArithmeticError):
                projection.directions(part, free, changes, rr.EO, lambda rhs: 0 * rhs)
        phase = np.exp(2j * np.pi * (np.arange(n) - rr.EO) * 2 / n)
        np.testing.assert_allclose(shifted, directions * phase, atol=1e-12)
        self.assertEqual(updated.shape, free.shape)
        for j, v in enumerate(updated):
            t = part.trace(j, n)
            mass = t.conj().T @ m @ t
            np.testing.assert_allclose(updated[-j], v.conj(), atol=1e-12)
            np.testing.assert_allclose(v.conj().T @ (mass @ v), np.eye(rank), atol=1e-12)
            np.testing.assert_allclose(
                v.conj().T @ (t.conj().T @ k @ t @ v), np.diag(basis.lam[j]), atol=1e-12
            )
            r = shifted[:, j]
            np.testing.assert_allclose(v @ (v.conj().T @ (mass @ r)), r, atol=1e-12)
        _, recovered = projection.enrich(part, free, np.zeros_like(shifted))
        self.assertEqual(recovered.shape, free.shape)
        with self.assertRaises(ValueError):
            projection.enrich(part, free[:, :, :2], directions)

    def test_layout_truncation_and_recovered_peak(self):
        n = 5
        lam = np.tile((2 * np.pi * np.array([525.0, 1280.0, 2050.0])) ** 2, (n, 1))
        blade = np.kron(np.ones((n, n)), np.diag(lam[0]))
        tip = np.tile([1.0, 0.0, 0.0], (n, 1))
        basis = WaveBasis(lam, blade, tip, tip)
        delta = np.array([0.0, 0.01, 0.02, -0.02, -0.01])
        gas = np.zeros((lam.size, lam.size), complex)
        part, a = layout.truncate(basis, gas, 2)
        for actual, expected in zip(
            part.system(delta, rr.EO), basis.system(delta, rr.EO, modes=2), strict=True
        ):
            np.testing.assert_allclose(actual, expected)
        with redirect_stdout(StringIO()):
            peak, j = layout.peak(part, a, delta)
        # Uncoupled oscillators, force and tip gains equal to one.
        self.assertEqual(j, 3)
        self.assertAlmostEqual(peak.hz, 525 * np.sqrt(1 + delta[j]), places=8)
        self.assertAlmostEqual(peak.amplitude * lam[j, 0] * (1 + delta[j]) * rr.LOSS, 1, places=8)
        with self.assertRaises(ValueError):
            layout.truncate(basis, gas, 4)
        with self.assertRaises(ArithmeticError):
            layout.peak(part, a, 0.3 + delta)

    def test_reciprocal_shapes_and_fallback(self):
        rng = np.random.default_rng(27)
        t0 = sparse.eye(5, 4, format="csr")
        t1 = sparse.csr_matrix(([1.0], ([4], [2])), shape=(5, 4))
        part = Sector(None, None, None, t0, t1, np.zeros(5), 1)
        for n in (5, 6):
            free = rng.normal(size=(n, 4, 3)).astype(complex)
            for j in range(1, (n + 1) // 2):
                free[j] += 1j * rng.normal(size=(4, 3))
                free[-j] = free[j].conj()
            a = rng.normal(size=(n, 5, 5))
            changes = a + a.transpose(0, 2, 1)
            psi, _ = projection._basis(part, free, False)
            w, p = projection._basis(part, free, True)
            self.assertFalse(np.iscomplexobj(w))
            np.testing.assert_allclose(w @ p, psi, atol=1e-13)
            expected = projection.project_changes(part, free, changes, standing=False)
            actual = projection.project_changes(part, free, changes)
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            free[-1] *= 1j
            self.assertIsNone(projection._basis(part, free, True)[1])

    def test_physical_added_stiffness_matches_all_modes(self):
        n = 5
        k = sparse.diags([40.0, 75.0], format="csr")
        tr = sparse.eye(2, format="csr")
        force = np.array([1.0 + 0.3j, 2.0])
        part = Sector(k, tr, k, tr, 0 * tr, force, 0)
        free = np.tile(np.eye(2, dtype=complex), (n, 1, 1))
        basis = WaveBasis.project(np.tile(k.diagonal(), (n, 1)), free, k, force, 0)
        shifts = tuple(np.array([[0.4 * j, 0.1], [0.1, -0.3 * j]]) for j in range(n))
        gas = aero.Feedback(0.3j * np.arange(n), np.array([1.0, 0.5]))
        added = projection.AddedStiffness(
            shifts, projection.project_changes(part, free, shifts), gas
        )
        hz = 0.95
        zero = np.zeros(n)
        expected = sweep(
            *basis.system(zero, rr.EO),
            [hz],
            rr.LOSS,
            feedback=added.project(part, free),
            direct=True,
        )
        check = full.balance(
            part,
            basis,
            free,
            None,
            zero,
            rr.EO,
            hz,
            rr.LOSS,
            modes=2,
            limit=0,
            feedback=added,
            tol=1e-12,
        )
        self.assertTrue(check.converged)
        np.testing.assert_allclose(check.tips, expected[0], atol=1e-13)
        y, derivative, residual = material_peak.tangent(
            part, basis, free, None, added, hz, tol=1e-11
        )
        step = 1e-6
        minus, plus = sweep(
            *basis.system(zero, rr.EO),
            [hz - step, hz + step],
            rr.LOSS,
            feedback=added.project(part, free),
            direct=True,
        )
        self.assertLess(residual, 1e-11)
        np.testing.assert_allclose(y, expected[0], atol=1e-13)
        np.testing.assert_allclose(derivative, (plus - minus) / (2 * step), rtol=1e-8)
        with self.assertRaises(ValueError):
            full.balance(part, basis, free, None, zero, rr.EO, hz, rr.LOSS, modes=2, rhs=force)

    def test_peak_can_reverse_single_frequency_ranking(self):
        hz = np.linspace(510, 530, 201)

        def response(f):
            f0 = np.array([518.01, 521.02])
            g = (1 + 0.01j) * f0**2 - f**2
            y = (0.01 * f0**2 * np.array([1.0, 1.001])) / g
            return y, 2 * f * y / g, 1e-12

        tips = response(hz[:, None])[0]
        control = abs(response(518.01)[0])
        self.assertEqual(control.argmax(), 0)
        self.assertLess(control.max(), 1.0005)
        for stride in (1, 2):
            result = material_peak.refine(hz[::stride], tips[::stride], response)
            first, second = result["peaks"]
            self.assertEqual([first["blade"], second["blade"]], [2, 1])
            self.assertAlmostEqual(first["hz"], 521.02, places=6)
            self.assertAlmostEqual(first["peak_um"] * 1e-6, 1.001, places=10)
            self.assertGreater(first["peak_um"] * 1e-6, 1.0005)
        with self.assertRaisesRegex(ArithmeticError, "bracket"):
            material_peak.refine(hz, tips, lambda f: response(f + 1))
        with self.assertRaises(ValueError):
            material_peak.refine(hz[::-1], tips, response)
        with self.assertRaises(ArithmeticError):
            material_peak.refine(hz, tips, lambda f: (np.ones(2), np.ones(2), np.nan))
        boundary = material_peak.refine(hz[:40], tips[:40], response)["peaks"][0]
        self.assertTrue(boundary["edge"])
        self.assertEqual(boundary["hz"], hz[39])

    def test_competing_blade_in_first_and_last_cell(self):
        grid = np.arange(10.0, 13.0)
        for centers in (np.array([10.0, 10.25]), np.array([12.0, 11.75])):

            def response(f):
                g = (1 + 0.01j) * centers**2 - f**2
                y = np.array([2.0, 3.0]) * 0.01 * centers**2 / g
                return y, 2 * f * y / g, 0

            tips = response(grid[:, None])[0]
            self.assertEqual(abs(tips).max(axis=0).argmax(), 0)
            result = material_peak.refine(grid, tips, response)
            best = result["peaks"][0]
            self.assertEqual(best["blade"], 2)
            self.assertAlmostEqual(best["hz"], centers[1], places=6)

    def test_optional_full_refinement_recovers_a_narrow_competitor(self):
        centers = np.array([508.76, 520.76, 540.81])
        loss = np.array([0.01, 0.01, 0.0005])

        def response(f):
            g = (1 + 1j * loss) * centers**2 - f**2
            y = np.array([1.0, 0.999, 1.02]) * loss * centers**2 / g
            return y, 2 * f * y / g, 0

        for points, leader in ((501, 1), (1001, 3)):
            grid = np.linspace(503.76, 553.76, points)
            tips = response(grid[:, None])[0]
            fast = material_peak.refine(grid, tips, response)
            self.assertEqual(fast["interior_skipped"], 1)
            self.assertEqual(fast["peaks"][0]["blade"], leader)
            checked = material_peak.refine(grid, tips, response, all_peaks=True)
            self.assertEqual(json.loads(json.dumps(checked, allow_nan=False)), checked)
            self.assertEqual(checked["interior_refined"], 3)
            self.assertEqual(checked["peaks"][0]["blade"], 3)
            self.assertAlmostEqual(checked["peaks"][0]["hz"], centers[-1], places=6)

    def test_hidden_trough_and_peak_inside_first_cell(self):
        grid = np.array([1.0, 2.0, 3.0])

        def trough(f):
            x = f - 2
            return np.array([2 - (x * x - 0.25) ** 2]), np.array([-4 * x * (x * x - 0.25)]), 0

        def edge(f):
            return np.array([5 - (f - 1.2) ** 2]), np.array([-2 * (f - 1.2)]), 0

        with self.assertRaisesRegex(ArithmeticError, "local maximum"):
            material_peak.refine(grid, trough(grid)[0].T, trough)
        result = material_peak.refine(grid, edge(grid)[0].T, edge)["peaks"][0]
        self.assertFalse(result["edge"])
        self.assertAlmostEqual(result["hz"], 1.2, places=6)

    def test_nearby_doublet_and_larger_grid_value(self):
        def valley(f):
            t = f - 2
            return np.array([2 + t**2 * (1e-4 - t**2)]), np.array([2 * t * (1e-4 - 2 * t**2)]), 0

        def lesser_peak(f):
            t = f - 2.5
            return (
                np.array([10 - t**2 / 8 + t**4 - t**6]),
                np.array([-t / 4 + 4 * t**3 - 6 * t**5]),
                0,
            )

        for end, curve, message in [(3, valley, "local maximum"), (4, lesser_peak, "exceeds")]:
            grid = np.array([1.0, 2.0, end])
            with self.assertRaisesRegex(ArithmeticError, message):
                material_peak.refine(grid, curve(grid)[0].T, curve, all_peaks=True)

    def test_equal_first_two_samples_do_not_duplicate_peak(self):
        def curve(f):
            return np.array([3 - (f - 1.5) ** 2]), np.array([-2 * (f - 1.5)]), 0

        grid = np.array([1.0, 2.0, 3.0])
        tips = curve(grid)[0].T
        for scale in (1, 2):  # An overly large grid estimate needs an independent check.
            result = material_peak.refine(grid, scale * tips, curve, all_peaks=True)
            self.assertEqual(len(result["peaks"]), 1)
            self.assertAlmostEqual(result["peaks"][0]["hz"], 1.5, places=6)

    def test_pattern_convolution_keeps_blade_order(self):
        rng = np.random.default_rng(900)
        for n in (5, 22):
            kernel = rng.normal(size=(3, n))
            patterns = rng.normal(size=(8, n))
            direct = np.stack(
                [
                    sum(weight * np.roll(kernel, j, axis=1) for j, weight in enumerate(d))
                    for d in patterns
                ]
            )
            np.testing.assert_allclose(mt.apply_pattern(kernel, patterns), direct, atol=1e-13)
            np.testing.assert_allclose(mt.apply_pattern(kernel, patterns[0]), direct[0], atol=1e-13)
        with self.assertRaises(ValueError):
            mt.apply_pattern(kernel, patterns[:, 1:])

    def test_one_interior_factor_matches_ring(self):
        rng = np.random.default_rng(44)
        t0 = sparse.eye(8, 6, format="csr")
        t1 = sparse.csr_matrix(([-1.0, 1.0], ([6, 7], [0, 1])), shape=(8, 6))
        a = rng.normal(size=(8, 8))
        k = sparse.csr_matrix(a.T @ a + np.eye(8))
        sector = Sector(k, k, k, t0, t1, np.zeros(8), 0)
        for n in [1, 2, 5, 6, 22]:
            with static_interface.inverse(sector, n, cache=True) as apply:
                for _ in range(2):
                    f = rng.normal(size=(6, n))
                    q = apply(f)
                    np.testing.assert_allclose(q, apply(f, reuse=False), atol=1e-13)
                    check = sector.assemble(k @ sector.expand(q))
                    np.testing.assert_allclose(check, f, rtol=1e-12, atol=1e-12)
                with self.assertRaises(ValueError):
                    apply(f * 1j)
        with static_interface.inverse(sector, 5) as solve:
            with self.assertRaises(ValueError):
                solve(np.ones((6, 5)), reuse=True)
        sector.k = sparse.csr_matrix(a)
        with self.assertRaises(ValueError), static_interface.inverse(sector, 5):
            self.fail("Asymmetric stiffness must be rejected")

    def test_force_and_derivative(self):
        pair = tetra(200.0)
        x = pair.x
        rng = np.random.default_rng(49)
        v = rng.standard_normal((4, 3))
        for u in (np.zeros_like(x), rng.normal(scale=0.06, size=x.shape)):
            k, f = pair(u, 0.01)
            np.testing.assert_allclose(mt.force(pair, u, 0.01), f, atol=1e-14)
            jac = mt.Derivative(pair, u, 0.01)
            term = jac(v)
            step = 1e-5
            diff = (pair(u + step * v, 0.01)[1] - pair(u - step * v, 0.01)[1]) / (2 * step)
            np.testing.assert_allclose(term, diff, rtol=1e-7, atol=1e-7)
            np.testing.assert_allclose(jac(v + 2j * v), (1 + 2j) * term, atol=1e-12)
            if u.any():
                self.assertGreater(np.linalg.norm(k @ v.ravel() - term), 0.1)
            np.testing.assert_allclose(jac(np.ones_like(v)), 0, atol=1e-12)

    def test_logarithm_at_close_and_separated_stretches(self):
        coeff = mt._log_divided_difference(np.array([1e-20, 1.0, 1.0 + 1e-12]))
        np.testing.assert_allclose(coeff, coeff.T)
        self.assertAlmostEqual(coeff[0, 1], 20 * np.log(10.0))
        self.assertAlmostEqual(coeff[1, 2], 1.0 - 5e-13, places=15)
        self.assertEqual(coeff[1, 1], 1.0)

    def test_frequency_derivative(self):
        k = sparse.diags([1.0, 4.0, 9.0, 16.0], format="csr")
        eye = sparse.eye(4, format="csr")
        f, v, _ = rm.first_mode(k, eye, eye, "scipy")
        self.assertAlmostEqual(rm.slope(f, v, k), 0.5 * f)
        with self.assertRaises(ArithmeticError):
            rm.first_mode(eye, eye, eye, "scipy")

    def test_rebalance_vs_independent_ring_root(self):
        groups = rm.Assembly(tetra(1e8), tetra(5e7))
        m = 1e-3 * sparse.eye(12, format="csr")
        t0 = sparse.csr_matrix(([1.0, 1.0], ([3, 7], [0, 1])), shape=(12, 2))
        t1 = sparse.csr_matrix(([1.0], ([11], [0])), shape=(12, 2))
        state = equilibrium(groups, m, t0 + t1, speed=rm.SPEED, thermal=rm.THERMAL)
        sector = Sector(state.stiffness, m, m, t0, t1, np.zeros(12), 3)
        d = np.array([0.02, -0.03, 0.015, 0.0, 0.04])
        with redirect_stdout(StringIO()), static_interface.inverse(sector, len(d)) as solve:
            states = rr.rebalance(sector, groups, state.displacement, d, solve, check_blade=True)
            with self.assertRaises(ArithmeticError):
                rm.equilibrate(
                    sector,
                    groups,
                    d,
                    np.repeat(states.base, len(d), axis=1),
                    lambda rhs: 0 * rhs,
                    limit=2,
                )
        first, u = states.first, states.balanced
        spin = rm.spin_load(m)
        for bad in (d[:-1], d - 2, 1j * d, d[:, None]):
            with self.assertRaises(ValueError):
                rm.residual(sector, groups, spin, u, bad)
        norm = np.linalg.norm(rm.residual(sector, groups, spin, u, d))
        accepted = rm.equilibrate(sector, groups, d, u, None, scale=1 + 1e8 * norm)
        np.testing.assert_array_equal(accepted, u)

        def equilibrium_error(q):
            local = sector.expand(q.reshape(2, -1))
            residual = []
            for j, e in enumerate(d):
                model = rm.Assembly(groups.blade, groups.disk, e)
                _, f = model(local[:, j].reshape(4, 3), rm.THERMAL)
                residual.append(f - spin @ (groups.x.ravel() + local[:, j]))
            return sector.assemble(np.column_stack(residual)).ravel()

        truth = root(equilibrium_error, np.zeros(2 * len(d)), tol=1e-10)
        self.assertTrue(truth.success)
        exact = sector.expand(truth.x.reshape(2, -1))
        np.testing.assert_allclose(u, exact, atol=1e-11, rtol=1e-7)
        self.assertLess(np.linalg.norm(u - exact), 1e-4 * np.linalg.norm(first - exact))

        # An impulse identifies the entire first variation. Check it against both
        # an equilibrated one-blade difference and the full nonuniform direction.
        free = np.tile(np.eye(2, dtype=complex), (len(d), 1, 1))
        kernel, _ = rm.impulse_response(sector, groups, state.displacement, len(d))
        args = (sector, free, groups, state.displacement, sector.expand(kernel))
        energy = projection.impulse_energy(*args)
        reference = projection.impulse_energy(*args, pair=states.one_blade)
        self.assertLess(np.linalg.norm(energy - reference) / np.linalg.norm(reference), 1e-4)
        lam = np.ones((len(d), 2))
        basis = WaveBasis(lam, energy, 0 * lam, 0 * lam)
        projected = basis.system(d, 0)[0] - np.eye(lam.size)
        direction = first - states.base

        def tangent(j, a):
            local = (states.base[:, 0] + a * direction[:, j]).reshape(groups.x.shape)
            return rm.Assembly(groups.blade, groups.disk, a * d[j])(local, rm.THERMAL)[0]

        h = 1e-3
        actual = projection.project_changes(
            sector, free, ((tangent(j, h) - tangent(j, -h)) / (2 * h) for j in range(len(d)))
        )
        self.assertLess(np.linalg.norm(projected - actual) / np.linalg.norm(actual), 1e-7)
        matrices = tuple(projection.stiffness_changes(sector, groups, d, u))
        for j, e in enumerate(d):
            model = rm.Assembly(groups.blade, groups.disk, e)
            a, _ = model(u[:, j].reshape(4, 3), rm.THERMAL)
            np.testing.assert_allclose(
                (sector.k + matrices[j] + spin).toarray(), a.toarray(), atol=1e-8
            )

    def test_nonuniform_modal_work(self):
        n = 5
        t0 = sparse.eye(4, 3, format="csr")
        t1 = sparse.csr_matrix(([1.0], ([3], [1])), shape=(4, 3))
        sector = Sector(None, None, None, t0, t1, np.zeros(4), 1)
        rng = np.random.default_rng(32)
        a = rng.standard_normal((n, 4, 4))
        changes = a + a.transpose(0, 2, 1)
        free = rng.standard_normal((n, 3, 2)) + 1j * rng.standard_normal((n, 3, 2))
        q = rng.standard_normal((n, 2)) + 1j * rng.standard_normal((n, 2))
        dk = projection.project_changes(sector, free, changes)
        independent = np.fft.fft(np.einsum("nki,ni->kn", free, q), axis=1, norm="ortho")
        local = sector.expand(independent)
        work = sum(np.vdot(v, k @ v) for v, k in zip(local.T, changes, strict=True))
        np.testing.assert_allclose(np.vdot(q, dk @ q.ravel()), work, atol=1e-12)

    def test_reject_invalid_inputs(self):
        with self.assertRaises(ValueError):
            rm.impulse_response(None, None, None, 0)
        with self.assertRaises(ValueError):
            rr.rebalance(None, None, None, [0.0, -1.0], None)
        with self.assertRaises(ValueError):
            rr.study(None, "scipy", verify=True)
        with self.assertRaises(ValueError):
            rm.Assembly(None, None, np.nan)(None)
        with self.assertRaises(ValueError):
            mt.Derivative(tetra(1.0), -2 * tetra(1.0).x, 0)
        with self.assertRaises(ValueError):
            mt.force(tetra(1.0), np.ones((4, 3), complex), 0)

    def test_nonsymmetric_static_correction(self):
        t0 = sparse.csr_matrix([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        t1 = sparse.csr_matrix([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        k = sparse.csr_matrix([[3.0, 1.0, 0.0], [1.0, 4.0, 1.0], [0.0, 1.0, 2.0]])
        sector = Sector(k, k, k, t0, t1, np.zeros(3), 0)
        j = k.toarray() + np.array([[0.0, 0.02, 0.0], [0.0, 0.0, 0.04], [0.0, 0.0, 0.0]])
        rng = np.random.default_rng(37)
        for n in [1, 5, 6]:
            f = rng.normal(size=(2, n))
            q, hist = mt.correction(sector, f, lambda v: j @ v, tol=1e-10)
            check = sector.assemble(j @ sector.expand(q))
            np.testing.assert_allclose(check, f, rtol=1e-9, atol=1e-10)
            self.assertLessEqual(max(h[-1] for h in hist), 1e-10)
            with static_interface.inverse(sector, n, cache=True) as solve:
                uniform = 1.0 + 1e-14 * f
                small, _ = mt.correction(sector, uniform, lambda v: j @ v, inverse=solve, tol=1e-10)
                np.testing.assert_allclose(
                    sector.assemble(j @ sector.expand(small)), uniform, atol=1e-9, rtol=0
                )
                real, residuals = mt.correction(
                    sector, f, lambda v: j @ v, inverse=solve, tol=1e-10
                )
                np.testing.assert_allclose(real, q, rtol=1e-9, atol=1e-10)
                self.assertLessEqual(max(h[-1] for h in residuals), 1e-10)
                with self.assertRaises(ArithmeticError):
                    mt.correction(sector, f, lambda v: j @ v, inverse=solve, limit=0)
            with self.assertRaises(ArithmeticError):
                mt.correction(sector, f, lambda v: j @ v, tol=1e-10, limit=0)
        q, hist = mt.correction(sector, f * 0, lambda v: j @ v)
        self.assertTrue(not q.any())
        with self.assertRaises(ValueError):
            mt.correction(sector, f * 1j, lambda v: j @ v)
