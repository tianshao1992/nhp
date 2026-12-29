"""Matrix-free and grid-rotation checks, independent of the disk mesh."""

import unittest
from dataclasses import replace
from fractions import Fraction
from unittest.mock import patch

import numpy as np

from nhp.forces.jenkins import Law
from nhp.harmonic import distributed
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid, rotate
from nhp.harmonic.jenkins import pairs, phasors, solve_jenkins


def problem():
    # Complex, nonreciprocal transfer to exercise the Hermitian transpose.
    rng = np.random.default_rng(5)
    g = 0.02 * (rng.normal(size=(4, 9, 9)) + 1j * rng.normal(size=(4, 9, 9)))
    g[0] = g[0].real
    q = rng.normal(size=(3, 3, 7)) * 0.04
    q[:, 0, 1] = [0.25, 1.2, 0.13]
    q[:, 1, 1] = [1.8, 0.6, 0.03]
    q[:, 2, 2] = [0.93, 1.3, 0.04]
    return g, phasors(q).reshape(4, 9), np.array([0.2, 0.3, 0.5]), Law(1.1, 0.7, 0.85, 0.46, 32)


class DistributedBalanceTests(unittest.TestCase):
    def test_small_force_units_cannot_certify_false_stick(self):
        q = np.zeros((1, 3, 3))
        q[0, 1, 1] = q[0, 2, 2] = 2.0
        a, b = (np.sqrt(7) + 1) / 4, (np.sqrt(7) - 1) / 4
        for s in (1.0, 1e-12):
            law = Law(s, s, 2 * s, 0.5, 4)
            g = np.array([np.eye(3) / s] * 2)
            false = JenkinsBalance(g, [[0, -1, 0], [0, 4, -4j]], [1.0], law)
            self.assertAlmostEqual(np.max(abs(false.residual(q))), 2 - a, delta=2e-10)
            with self.assertRaisesRegex(ArithmeticError, "Newton residual"):
                false.newton(phasors(q), limit=0)
            free = phasors(q).reshape(2, 3) + np.array(
                [[0.0, 0.0, 0.0], [0, a + 1j * b, b - 1j * a]]
            )
            eq = JenkinsBalance(g, free, [1.0], law)
            orbit, lin = eq.newton(phasors(0.9 * q), with_tangent=True)
            np.testing.assert_allclose(orbit.displacement, phasors(q), atol=1e-10, rtol=0)
            self.assertTrue(orbit.slipped[0])
            self.assertLess(np.max(abs(lin.residual)), 1e-10)
            self.assertAlmostEqual(orbit.work[0] / s, 4 * np.pi * b, delta=1e-9)

    def test_weak_reference_matches_exact_phase_and_fixed_grid_replay(self):
        for dtype, delta in ((np.float32, 4e-7), (np.float64, 1.6000016e-11)):
            area = np.full(4, 0.25, dtype=dtype)
            q = np.zeros((4, 3, 3), dtype=dtype)
            q[:, 2, 1] = [4, delta, -4, 0]
            q[:, 2, 2] = [0, delta, 0, 0]
            q[:, 1, 1:] = [1.7, 0.8]
            grid = PhaseGrid(2)
            self.assertAlmostEqual(grid.phase(q, area)[0], np.pi / 4, delta=2e-15)
            for steps in (8, 32, 64):
                law = Law(1, 1, 2, 0.3, steps)
                fixed = PhaseGrid(None, np.pi / 4)
                ref = fixed.reaction(q.astype(float), area.astype(float), law)
                eq = JenkinsBalance(np.zeros((2, 12, 12)), np.zeros((2, 12)), area, law, grid=grid)
                for force in (grid.reaction(q, area, law), eq.orbit(q).reaction):
                    np.testing.assert_allclose(force, ref, rtol=0, atol=1e-13)
            q[:, 2, 2] = 0
            self.assertEqual(grid.phase(q, area)[0], 0)
            q[1, 2, 1] = 1.59e-11
            with self.assertRaisesRegex(ArithmeticError, "Cannot lock"):
                grid.phase(q, area)

    def test_reference_cancellation_includes_roundoff_of_area_products(self):
        area = np.array([0.1, 0.2, 0.7])
        q = np.zeros((3, 3, 3))
        q[:, 2, 1] = [-7, 1e-10, 1]
        q[1, 2, 2] = 1e-10
        a, b = [
            float(sum(Fraction(w) * Fraction(x) for w, x in zip(area, col, strict=True)))
            for col in q[:, 2, 1:].T
        ]
        for power in (-590, 0, 590):
            angle, grad = PhaseGrid(2).phase(np.ldexp(q, power), area)
            self.assertAlmostEqual(angle, np.arctan2(b, a), delta=2e-15)
            expected = area[:, None] * np.array([-b, a]) / (a * a + b * b)
            np.testing.assert_allclose(np.ldexp(grad[:, 2, 1:], power), expected, rtol=3e-15)

    def test_scaled_phase_and_newton_return_the_same_closed_branch(self):
        for s in (1e-180, 1.0, 1e180):
            q = np.zeros((1, 3, 3))
            q[0, 0, 1:] = [s, 2 * s]
            _, grad = PhaseGrid(0).phase(q, np.ones(1))
            np.testing.assert_allclose(s * grad[0, 0, 1:], [-0.4, 0.2], rtol=2e-15)
            self.assertAlmostEqual(np.vdot(grad, distributed._rate(q)), -1, delta=1e-15)
            q[0, 0] = [-s, s, 0]
            g = np.zeros((2, 3, 3))
            g[:, 0, 0] = s
            free = np.zeros((2, 3))
            free[:, 0] = [-1.55 * s, 0.6 / np.pi * s]
            law = Law(1 / s, 1 / s, 1, 0, 32)
            for axis in (None, 0):
                eq = JenkinsBalance(g, free, [1.0], law, grid=PhaseGrid(axis))
                for flag in (False, True):
                    with self.subTest(scale=s, axis=axis, tangent=flag):
                        result = eq.newton(phasors(q), with_tangent=flag, tol=1e-9 * s, limit=4)
                        orbit = result[0] if flag else result
                        np.testing.assert_allclose(
                            orbit.displacement[:, 0, 0] / s,
                            [-0.775, 0.3 / np.pi],
                            atol=1e-12,
                            rtol=0,
                        )
                        self.assertEqual(orbit.opened[0], 0)

    def test_newton_and_replay_retain_small_compatibility_defects(self):
        # In the first case part of q is lost when added to G F. In the second
        # both parenthesizations lose G F next to the larger displacement.
        for x, stiffness, compliance, prescribed in (
            (1024 + 1.1e-10, 2.0**-10, 2.0**20, None),
            (2.0**21, 1.0, 2.0**-54, 2.0**21),
        ):
            q = np.zeros((1, 3, 3))
            q[0, 0, 1] = q[0, 0, 2] = x
            g = np.zeros((2, 3, 3))
            g[1, 0, 0] = compliance
            drive = x + compliance * (stiffness * x) if prescribed is None else prescribed
            free = np.zeros((2, 3), complex)
            free[1, 0] = drive * (1 - 1j)
            law = Law(stiffness, stiffness, 2 * stiffness * x, 0, 32)
            eq = JenkinsBalance(g, free, [1.0], law)
            ref = float(
                Fraction(x) * (1 + Fraction(compliance) * Fraction(stiffness)) - Fraction(drive)
            )
            self.assertGreater(ref, 1e-10)
            for residual in (eq.residual(q), eq.linearize(q).residual):
                np.testing.assert_array_equal(residual[0, 0, 1:], [ref, ref])
            for flag in (False, True):
                with self.assertRaisesRegex(ArithmeticError, "Newton residual"):
                    eq.newton(phasors(q), limit=0, tol=1e-10, with_tangent=flag)
                eq.newton(phasors(q), limit=0, tol=2e-10, with_tangent=flag)

    def test_lost_phase_rejects_a_trial_but_not_the_whole_newton_step(self):
        g = np.zeros((2, 3, 3))
        g[:, 0, 0] = 1.0
        free = np.zeros((2, 3))
        free[:, 0] = [-1.55, 0.6 / np.pi]
        law = Law(1.0, 1.0, 1.0, 0.0, 32)
        eq = JenkinsBalance(g, free, [1.0], law, grid=PhaseGrid(0))
        q = np.zeros(eq.shape)
        q[0, 0, :2] = [-1.0, 1.0]
        state = eq.linearize(q)
        change = state.solve(state.residual)
        # The first full step loses its reference, the half step decreases R.
        with self.assertRaisesRegex(ArithmeticError, "Cannot lock"):
            eq.residual(q - change)
        self.assertLess(
            np.linalg.norm(eq.residual(q - change / 2)), 0.6 * np.linalg.norm(state.residual)
        )
        for tangent in (False, True):
            with self.subTest(tangent=tangent):
                with self.assertRaisesRegex(ArithmeticError, "Cannot lock"):
                    eq.newton(phasors(q - change), with_tangent=tangent)
                result = eq.newton(phasors(q), with_tangent=tangent, limit=3)
                orbit = result[0] if tangent else result
                self.assertEqual(orbit.iterations, 3)
                np.testing.assert_array_equal(orbit.opened, [0])
                np.testing.assert_allclose(orbit.displacement[:, 0], free / 2, atol=1e-13, rtol=0)

    def test_small_phase_reference_cannot_corrupt_the_closed_normal_tangent(self):
        # Fully closed, frictionless, unit compliance and normal stiffness.
        # J = 2I on the normal subspace regardless of the chosen grid.
        for dtype, h, a, b, high in (
            (np.int8, 2, 1, 0, 100),
            (np.float32, 3, 1e-9, 0, 0.1),
            (np.float64, 3, 1e-9, 3.5e-10, 0.1),
        ):
            with self.subTest(dtype=dtype):
                g = np.zeros((h + 1, 3, 3))
                g[:, 0, 0] = 1
                eq = JenkinsBalance(
                    g, np.zeros((h + 1, 3)), [1.0], Law(1, 1, 200, 0, 32), grid=PhaseGrid(0)
                )
                q = np.zeros(eq.shape, dtype=dtype)
                q[0, 0, [1, 2, -2]] = [a, b, high]
                v = np.zeros(eq.shape)
                v[0, 0, 2] = 1
                lin = eq.linearize(q)
                j = lin.jacobian
                step = 1e-5
                diff = (eq.residual(q + step * v) - eq.residual(q - step * v)) / (2 * step)
                np.testing.assert_allclose(diff, 2 * v, atol=2e-11, rtol=0)
                np.testing.assert_allclose(j @ v.ravel(), 2 * v.ravel(), atol=2e-13, rtol=0)
                np.testing.assert_allclose(lin.solve(v), v / 2, atol=2e-13, rtol=0)
                for k in (-1, -2):
                    w = np.zeros(eq.shape)
                    w[0, 0, k] = 1
                    np.testing.assert_allclose(j.T @ w.ravel(), 2 * w.ravel(), atol=2e-13, rtol=0)
                    np.testing.assert_allclose(
                        lin.solve(w, transpose=True), w / 2, atol=2e-13, rtol=0
                    )

    def test_single_precision_sliding_state_matches_its_promoted_coefficients(self):
        eq = JenkinsBalance(*problem(), grid=PhaseGrid(2, 0.13))
        q = pairs(eq.free).astype(np.float32)
        v = np.random.default_rng(41).normal(size=q.size)
        ref = eq.linearize(q.astype(float))
        state = eq.linearize(q)
        for op, expected in ((state.jacobian, ref.jacobian), (state.jacobian.T, ref.jacobian.T)):
            np.testing.assert_allclose(op @ v, expected @ v, atol=2e-13, rtol=0)
        np.testing.assert_array_equal(state.orbit.displacement, ref.orbit.displacement)

    def test_closed_increment_cannot_disappear_in_the_preload(self):
        # F = kn*q, so R = 101*q - free. One case used to admit a false
        # equilibrium, the other rejected the true one even after correction.
        g = np.zeros((2, 3, 3))
        g[0, 0, 0] = 100.0
        for preload, seed, load in ((1e6, 5e-11, 5e-11), (1e5, 0.3, 30.3)):
            q = np.zeros((1, 3, 3))
            q[0, 0, 0] = seed
            free = np.zeros((2, 3))
            free[0, 0] = load
            for mu in (0.0, 0.3):
                law = Law(1, 1, preload, mu, 32)
                eq = JenkinsBalance(g, free, [1.0], law)
                expected = 101 * seed - load
                for r in (eq.residual(q), eq.linearize(q).residual):
                    self.assertAlmostEqual(r[0, 0, 0], expected, delta=5e-15)
                for tangent in (True, False):
                    if abs(expected) > 1e-10:
                        with self.assertRaisesRegex(ArithmeticError, "Newton residual"):
                            eq.newton(phasors(q), limit=0, with_tangent=tangent)
                    solved = eq.newton(phasors(q), limit=1, with_tangent=tangent)
                    orbit = solved[0] if tangent else solved
                    x = orbit.displacement[0, 0, 0].real
                    self.assertAlmostEqual(101 * x, load, delta=1e-14 * load)
                    self.assertEqual(orbit.reaction[0, 0, 0], x)

    def test_offset_fallback_perturbs_the_increment_in_original_point_order(self):
        # The prescribed FD step is much smaller than one ulp of the large load.
        q = np.zeros((3, 3, 3))
        q[:, 0, 0] = [0.5, -2.0, 0.25]
        area = np.array([0.25, 0.25, 0.5])
        eq = JenkinsBalance(
            np.zeros((2, 9, 9)),
            np.zeros((2, 9)),
            area,
            Law(1, 1, 0, 0, 32, method="chord"),
            preload_offset=[2.0**54, 1.0, 2.0**54],
        )
        with self.assertWarnsRegex(RuntimeWarning, "Central differences"):
            state = eq.linearize(q, fallback=2.0**-20)
        np.testing.assert_array_equal(state.orbit.opened, [0, 1, 0])
        np.testing.assert_array_equal(state.reaction[0, :, 0], area * [0.5, -1, 0.25])
        np.testing.assert_array_equal(state.force_partials["preload"][:, 0, 0], area * [0, -1, 0])
        np.testing.assert_array_equal(state.force_partials["kn"][:, 0, 0], area * [0.5, 0, 0.25])

    def test_point_preload_combines_before_motion_and_is_subtracted_once(self):
        p = 2.0**54
        for h in (1, 3):
            q = np.zeros((3, 3, 1 + 2 * h))
            q[:, 0, 0] = [0.5, -4.0, -7.0]
            q[:, 0, 1] = [0.1, 1.0, 0.1]
            area = np.array([0.25, 0.5, 0.25])
            offset = np.array([-p, -p + 4, -p + 6])
            args = np.zeros((h + 1, 9, 9)), np.zeros((h + 1, 9)), area
            for method in ("return", "continuous"):
                law = Law(1, 1, p, 0, 32, method=method)
                eq = JenkinsBalance(*args, law, preload_offset=offset)
                orbit = eq.orbit(q)
                replay = eq.grid.reaction(q, area, law, preload_offset=offset)
                np.testing.assert_array_equal(orbit.contact_arcs(law), [-1, 1, 0])
                np.testing.assert_allclose(orbit.opened, [0, 0.5, 1], atol=1e-14)
                expected = area * [0.5, 1 / np.pi - 4, -6]
                for reaction in (replay, orbit.reaction):
                    np.testing.assert_allclose(reaction[0, :, 0], expected, rtol=0, atol=1e-14)
                if method == "return":
                    lin = eq.linearize(q)
                    np.testing.assert_allclose(lin.reaction, replay, atol=1e-14)
                    dp = lin.force_partials["preload"][:, 0, 0]
                    np.testing.assert_allclose(dp, area * [0, -0.5, -1], atol=1e-14)

    def test_parameter_columns_are_cached_without_borrowing_mutable_inputs(self):
        args = problem()
        g, free, _, _ = args
        eq = JenkinsBalance(*args, grid=PhaseGrid(2), preload_offset=[0.08, -0.04, 0.02])
        q = pairs(free)
        ref = eq.linearize(q)
        columns = ref.partials
        self.assertIs(type(columns), dict)
        with patch.object(
            distributed, "_parameter_columns", wraps=distributed._parameter_columns
        ) as build:
            state = eq.linearize(q)
            build.assert_not_called()
            g[:] = 0
            state.force_partials["kn"][:] = 0
            self.assertIs(state.partials, state.partials)
            build.assert_called_once()
            for key, column in columns.items():
                np.testing.assert_array_equal(state.partials[key], column)
            self.assertIs(replace(state).partials, state.partials)
            build.assert_called_once()
        self.assertFalse(eq.g.flags.writeable)
        self.assertTrue(g.flags.writeable)
        self.assertIs(JenkinsBalance(eq.g, *args[1:]).g, eq.g)
        # Even a read-only view can have a mutable base.
        view = g.view()
        view.flags.writeable = False
        copy = JenkinsBalance(view, *args[1:])
        g[:] = 1
        np.testing.assert_array_equal(copy.g, 0)

    def test_read_only_owner_with_a_writable_alias_keeps_one_tangent(self):
        # DC equilibrium with F_n = kn*q_n and J_nn = 1 + G_nn*kn.
        g = np.zeros((2, 3, 3))
        g[0, 0, 0] = 0.125
        alias = g.view()
        g.flags.writeable = False
        q = np.zeros((1, 3, 3))
        q[0, 0, 0] = 0.5
        free = np.zeros((2, 3))
        free[0, 0] = 0.5625
        eq = JenkinsBalance(g, free, [1.0], Law(1, 1, 1, 0, 32))
        cached, deferred = eq.linearize(q), eq.linearize(q)
        self.assertAlmostEqual(cached.partials["kn"][0, 0, 0], 0.0625)
        alias[0, 0, 0] = 0.5
        np.testing.assert_allclose(eq.residual(q), 0, atol=1e-14)
        v = 2 * q
        for state in (cached, deferred):
            np.testing.assert_allclose(state.residual, 0, atol=1e-14)
            for op in (state.jacobian, state.jacobian.T):
                np.testing.assert_allclose(op @ v.ravel(), 1.125 * v.ravel(), atol=1e-14, rtol=0)
            self.assertAlmostEqual(state.partials["kn"][0, 0, 0], 0.0625)
            dual = state.contributions(eq.reaction_dual(v))
            self.assertAlmostEqual(dual["kn"].sum(), -np.vdot(v, state.partials["kn"]))
        with self.assertRaises(ValueError):
            eq.g.flags.writeable = True
        with self.assertRaises(AttributeError):
            eq.g = alias

    def test_reusing_load_or_area_buffers_cannot_change_an_existing_model(self):
        g = np.zeros((2, 6, 6))
        g[0] = np.eye(6) / 8
        q = np.zeros((2, 3, 3))
        q[:, 0, 0] = 0.5
        law = Law(1, 1, 1, 0, 32)
        for field, change in (("free", 0.125), ("area", 0.03125)):
            with self.subTest(field=field):
                free = np.zeros((2, 6))
                free[0, ::3] = [0.515625, 0.546875]
                area = np.array([0.25, 0.75])
                eq = JenkinsBalance(g, free, area, law)
                first = eq.linearize(q)
                np.testing.assert_allclose(first.residual, 0, atol=1e-14)
                if field == "free":
                    free[0, 0] += change
                else:
                    area[:] = [0.75, 0.25]
                # A new frequency or load case must see the new inputs.
                updated = JenkinsBalance(eq.g, free, area, law)
                self.assertAlmostEqual(np.max(abs(updated.residual(q))), change)
                np.testing.assert_allclose(eq.residual(q), 0, atol=1e-14)
                other = JenkinsBalance(eq.g, eq.free, eq.area, law, fast_windows=True)
                for name in ("g", "free", "area"):
                    self.assertIs(getattr(eq, name), getattr(other, name))
                    self.assertFalse(getattr(eq, name).flags.writeable)
                for lin in (first, eq.linearize(q), other.linearize(q)):
                    np.testing.assert_allclose(lin.partials["kn"][:, 0, 0], [1 / 64, 3 / 64])

    def test_scaled_tangent_and_adjoint_residuals(self):
        data = problem()
        q = pairs(data[1])
        lin = JenkinsBalance(*data, grid=PhaseGrid(2, -0.19)).linearize(q)
        b = np.random.default_rng(98).normal(size=q.shape)
        for transpose in (False, True):
            op = lin.jacobian.T if transpose else lin.jacobian
            for scale in (1e-175, 1.0, 1e160):
                x = lin.solve(b * scale, transpose=transpose)
                residual = op @ (x.ravel() / scale) - b.ravel()
                self.assertLess(np.linalg.norm(residual), 2e-10 * np.linalg.norm(b))
        np.testing.assert_array_equal(lin.solve(0 * b), 0)
        for bad in (np.nan, np.inf, 1e-320):
            with self.assertRaises(ValueError):
                lin.solve(np.full_like(b, bad))

    def test_mixed_transfer_replays_force_and_rejects_a_large_correction(self):
        eq = JenkinsBalance(*problem(), grid=PhaseGrid(2))
        q = pairs(eq.newton().displacement.reshape(eq.free.shape))
        offset = np.full_like(q, 1e-6)
        with self.assertRaisesRegex(ArithmeticError, "nearby"):
            eq.mixed_step(q + offset)
        with self.assertRaisesRegex(ArithmeticError, "replay"):
            eq.mixed_step(q + offset, displacement_tol=1e-4, force_tol=1e-18)
        with self.assertRaises(ValueError):
            eq.mixed_step(q, force_tol=0)
        orbit, defect = eq.mixed_step(q + offset, displacement_tol=1e-4)
        updated = pairs(orbit.displacement.reshape(eq.free.shape))
        np.testing.assert_allclose(updated, q, atol=1e-10)
        self.assertAlmostEqual(defect, np.max(abs(eq.orbit(updated).reaction - orbit.reaction)))
        self.assertLess(defect, 1e-9)
        trial = updated + pairs(
            (eq.g @ orbit.reaction.reshape(*eq.free.shape, 1))[..., 0] - eq.free
        )
        self.assertLess(np.max(abs(trial)), 1e-12)

    def test_fixed_grid_reuses_the_original_equations(self):
        data = problem()
        eq = JenkinsBalance(*data)
        a = solve_jenkins(*data)
        b = eq.solve()
        self.assertEqual(a.iterations, b.iterations)
        np.testing.assert_allclose(a.displacement, b.displacement, atol=1e-13)
        self.assertTrue(b.slipped[0])
        self.assertGreater(b.opened[1], 0)
        self.assertFalse(b.slipped[2])
        q = pairs(b.displacement.reshape(eq.free.shape))
        self.assertLess(np.max(abs(eq.residual(q))), 1e-9)
        self.assertEqual(eq.solve(initial=b.displacement).iterations, 1)

    def test_newton_is_local_and_checks_the_terminal_step(self):
        eq = JenkinsBalance(*problem(), grid=PhaseGrid(2))
        a = eq.solve()
        b = eq.newton()
        np.testing.assert_allclose(a.displacement, b.displacement, atol=1e-9)
        self.assertLess(
            np.max(abs(eq.residual(pairs(b.displacement.reshape(eq.free.shape))))), 1e-10
        )
        self.assertEqual(eq.newton(b.displacement, limit=0).iterations, 0)
        with self.assertRaises(ArithmeticError):
            eq.newton(limit=0)
        with self.assertRaises(ValueError):
            eq.newton(tol=0)
        with self.assertRaises(ArithmeticError):
            eq.newton(limit=b.iterations - 1)
        self.assertEqual(eq.newton(limit=b.iterations).iterations, b.iterations)

    def test_rotation_and_shift_equivariance(self):
        args = problem()
        q = pairs(args[1])
        q[0, 2, 2] = 0.5  # Intermittent sliding with a narrow return to stick.
        shift = np.pi / args[-1].samples
        a = rotate(q, shift)
        np.testing.assert_allclose(rotate(a, -shift), q, atol=1e-15)
        fixed = JenkinsBalance(*args)
        moving = JenkinsBalance(*args, grid=PhaseGrid(2, 0.1))

        def error(eq):
            f = pairs(eq.orbit(q).reaction.reshape(eq.free.shape))
            actual = pairs(eq.orbit(a).reaction.reshape(eq.free.shape))
            return np.max(abs(rotate(f, shift) - actual))

        self.assertGreater(error(fixed), 1e-5)
        self.assertLess(error(moving), 1e-12)

    def test_optional_switch_correction_does_not_relax_the_accepted_tangent(self):
        g = np.tile(0.1 * np.eye(3), (2, 1, 1))
        initial = np.zeros((2, 1, 3))
        initial[1, 0, 1] = 1
        eq = JenkinsBalance(g, 1.2 * initial[:, 0], [1], Law(1, 1, 1, 1, 32))
        with self.assertRaises(ArithmeticError):
            eq.newton(initial)
        with self.assertWarns(RuntimeWarning):
            orbit = eq.newton(initial, fallback=1e-7)
        q = pairs(orbit.displacement.reshape(2, 3))
        self.assertLess(np.max(abs(eq.linearize(q).residual)), 1e-10)
        with self.assertRaises(ArithmeticError):
            eq.linearize(pairs(initial[:, 0]))

    def test_forward_and_adjoint_including_motion_of_grid(self):
        args = problem()
        q = pairs(args[1])
        rng = np.random.default_rng(193)
        x, y = rng.normal(size=(2, q.size))
        for grid in (PhaseGrid(), PhaseGrid(None, 0.2), PhaseGrid(2, 0.1)):
            eq = JenkinsBalance(*args, grid=grid)
            lin = eq.linearize(q)
            np.testing.assert_allclose(lin.residual, eq.residual(q), atol=2e-13)
            np.testing.assert_allclose(lin.reaction, eq.orbit(q).reaction, atol=2e-13)

            def force(a):
                return pairs(eq.orbit(a).reaction.reshape(eq.free.shape))

            for op, f in [(lin.jacobian, eq.residual), (lin.force_jacobian, force)]:
                self.assertAlmostEqual(y @ (op @ x), x @ (op.T @ y), places=12)
                delta = x.reshape(q.shape) * 1e-7
                diff = (f(q + delta) - f(q - delta)) / (2e-7)
                np.testing.assert_allclose(op @ x, diff.ravel(), atol=1e-8, rtol=1e-8)
            adj = lin.solve(y.reshape(q.shape), transpose=True)
            for name, r in lin.partials.items():

                def residual(step):
                    law = replace(eq.law, **{name: getattr(eq.law, name) + step})
                    return JenkinsBalance(*args[:-1], law, grid=grid).residual(q)

                fd = (residual(1e-6) - residual(-1e-6)) / 2e-6
                np.testing.assert_allclose(r, fd, atol=1e-9)
                self.assertAlmostEqual(np.vdot(adj, r), np.vdot(lin.solve(r), y), places=9)

    def test_all_four_amplitude_derivatives_after_resolving(self):
        args = problem()
        eq = JenkinsBalance(*args, grid=PhaseGrid(2))
        q = pairs(eq.solve().displacement.reshape(eq.free.shape))
        lin = eq.linearize(q)
        a, b = eq.area @ q[:, 2, 1:3]
        obs = np.zeros_like(q)
        obs[:, 2, 1:3] = eq.area[:, None] * np.array([a, b]) / np.hypot(a, b)
        adj = lin.solve(obs, transpose=True)
        self.assertEqual(set(lin.partials), {"kn", "kt", "preload", "mu"})
        for name, r in lin.partials.items():

            def amplitude(step):
                law = replace(eq.law, **{name: getattr(eq.law, name) + step})
                orbit = JenkinsBalance(*args[:-1], law, grid=eq.grid).solve()
                return abs(eq.area @ orbit.displacement[1, :, 2])

            fd = (amplitude(1e-5) - amplitude(-1e-5)) / 2e-5
            self.assertAlmostEqual(-np.vdot(adj, r), fd, delta=3e-7)

    def test_invalid_grid_and_unresolved_solve(self):
        args = problem()
        eq = JenkinsBalance(*args, grid=PhaseGrid(1))
        for k in (-1, 3, 1.0, True):
            with self.assertRaises(ValueError):
                PhaseGrid(k)
        with self.assertRaises(ArithmeticError):
            eq.residual(np.zeros(eq.shape))
        with self.assertRaises(ValueError):
            eq.solve(mix=0)
        q = pairs(eq.free)
        for blocks in [np.zeros((3, 7, 7)), np.ones((3, 21, 21), complex)]:
            with self.assertRaises(ValueError):
                eq.jacobian(q, blocks=blocks)
        lin = eq.linearize(q)
        with patch("nhp.harmonic.distributed.gmres", return_value=(np.zeros(q.size), 0)):
            with self.assertRaises(ArithmeticError):
                lin.solve(q)
        smooth = JenkinsBalance(*args[:-1], replace(args[-1], mu=0))
        self.assertNotIn("mu", smooth.linearize(q).partials)
