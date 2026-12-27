"""Independent return map on a coupled 8-DOF chain with short slip intervals."""

import unittest
from dataclasses import replace
from math import tau
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp

from nhp.analysis import AdaptiveContact
from nhp.fem import ContactHarmonics
from research.sparse_solvers.contact_branch import CASES, OMEGA, correct, trace
from research.sparse_solvers.contact_duration import crossings, follow, grazing
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_refinement import _audit, spectrum
from research.sparse_solvers.contact_replay import (
    _hidden_entry,
    _normal_event,
    integrate,
    recontact,
    replay,
)
from research.sparse_solvers.contact_shooting import SIZE, _Cycle, _difference_pair, _seed, diagnose


class ShootingTests(unittest.TestCase):
    def test_simultaneous_release_and_separation_has_no_regular_tangent(self):
        law = self.case.law(10)
        separating = _Cycle(law, OMEGA, 0, ["open", "positive", "open"])
        releasing = _Cycle(law, OMEGA, 0, ["open", "positive", "elastic", "negative", "open"])
        # N*=0, N*′<0, kₜ vₜ=μ kₙ vₙ. Either single guard would miss the tie.
        vt, vn = chain(4)[1].toarray().T
        d = -law.n0 / law.ky * vn / (vn @ vn)
        v = -vn / (vn @ vn) - law.mu * law.ky / law.kx * vt / (vt @ vt)
        z = separating.lift(1, np.r_[d, v], 0.5)
        self.assertLess(separating.normal @ separating.matrices["positive"] @ z, 0)
        for cycle in (separating, releasing):
            self.assertAlmostEqual(cycle.guards[1] @ z, 0)
            with self.assertRaisesRegex(ArithmeticError, "Competing"):
                cycle.check_exit(1, z)
        z[8:16] += vt
        separating.check_exit(1, z)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            separating.advance(None, np.zeros(SIZE))

    def test_nonfinite_end_cannot_pass_a_finite_event_time_check(self):
        def corrupt(*args, **kwargs):
            end, modes, edges = integrate(*args, **kwargs)
            end[-1] = np.nan
            return end, modes, edges

        with patch("research.sparse_solvers.contact_replay.integrate", side_effect=corrupt):
            with self.assertRaisesRegex(ArithmeticError, "closure"):
                replay(self.case, 560, self.roots[0])

    def test_first_step_after_separation_can_include_recontact(self):
        # N(t)=t(t−ε). A zero at t=0 can hide the actual incoming event.
        def first_entry(remove):
            def entry(t, y):
                return _normal_event(y[0], y[1], t) if remove else y[0]

            entry.terminal, entry.direction = True, 1
            sol = solve_ivp(
                lambda t, y: [y[1], 2],
                (0, 0.01),
                [0, -0.001],
                first_step=0.01,
                method="DOP853",
                events=entry,
            )
            return sol.t[-1]

        self.assertEqual(first_entry(False), 0)
        self.assertAlmostEqual(first_entry(True), 0.001, places=12)

    def test_difference_step_uses_only_the_two_perturbed_returns(self):
        def estimate(u, h):
            if h > 1e-7:
                raise ArithmeticError("different event order")
            return np.diag([0.9, 0.4 + 6e9 * h**2])

        a, b, h, change, scheme = _difference_pair(SimpleNamespace(difference=estimate), None)
        self.assertEqual(scheme, "central")
        self.assertEqual(h, 2.5e-8)
        self.assertLess(change, 3e-5)
        self.assertGreater(a[1, 1], b[1, 1])
        bad = SimpleNamespace(difference=lambda u, h: np.eye(2) / h)
        with self.assertRaisesRegex(ArithmeticError, "stable adjacent"):
            _difference_pair(bad, None)

    def test_extrapolation_needs_three_adjacent_maps_with_quadratic_decay(self):
        def evaluate(values):
            it = iter(values)
            return _difference_pair(
                SimpleNamespace(difference=lambda u, h: next(it) * np.eye(2)), None, levels=3
            )

        a, b, _, change, scheme = evaluate((1.016, 1.004, 1.001))
        self.assertEqual(scheme, "richardson")
        self.assertLess(change, 1e-14)
        for m in (a, b):
            np.testing.assert_allclose(m, np.eye(2), atol=1e-14)
        for bad in ((1.016, 1.004, 1.007), (1.016, 1.004, 1.0039), (1.016, 1.004, 1.002)):
            with self.assertRaisesRegex(ArithmeticError, "stable adjacent"):
                evaluate(bad)

    def test_one_step_can_hide_both_normal_crossings(self):
        # N = ε² − (t−1/2)². Endpoints are negative for every test.
        def maximum(t, s):
            return s[1]

        def entry(t, s):
            return s[0]

        for gap in (-1e-6, 0, 1e-6):
            sol = solve_ivp(
                lambda t, s: [s[1], -2],
                (0, 1),
                [gap - 0.25, 1],
                method="DOP853",
                first_step=1,
                events=[entry, maximum],
                dense_output=True,
            )
            self.assertEqual(len(sol.t_events[0]), 0)
            if gap == 0:
                with self.assertRaisesRegex(ArithmeticError, "grazing"):
                    _hidden_entry(sol, lambda s: s[0])
            elif gap > 0:
                self.assertAlmostEqual(_hidden_entry(sol, lambda s: s[0]), 0.499, places=10)
            else:
                self.assertIsNone(_hidden_entry(sol, lambda s: s[0]))

    def test_smaller_steps_must_still_form_an_unbroken_pair(self):
        def materialize(u, h):
            if h >= 2e-7 / 64 or h == 2e-7 / 256:
                raise ArithmeticError("changed sequence")
            return np.eye(2)

        model = SimpleNamespace(difference=materialize)
        with self.assertRaisesRegex(ArithmeticError, "changed sequence"):
            _difference_pair(model, None, levels=7)
        self.assertEqual(_difference_pair(model, None)[2], 2e-7 / 1024)

    @classmethod
    def setUpClass(cls):
        cls.case = CASES[31]
        _, cls.roots = trace(cls.case)

    def test_match_jacobian_includes_event_times_and_reset(self):
        out = self.roots[0]
        law = self.case.law(self.case.target)
        start, modes, seed = _seed(law, OMEGA, out.x, out.displacement)
        cycle = _Cycle(law, OMEGA, start, modes)
        _, jac = cycle.match(seed)
        direction = np.sin(np.arange(len(seed)))
        ds = 1e-7
        r1, _ = cycle.match(seed + ds * direction)
        r0, _ = cycle.match(seed - ds * direction)
        np.testing.assert_allclose((r1 - r0) / (2 * ds), jac @ direction, rtol=2e-6, atol=2e-7)
        self.assertEqual(cycle.n, SIZE * len(modes))

    def test_even_harmonics_repeat_the_same_orbit_and_square_the_radius(self):
        def repeat(z):
            result = np.zeros((2 * len(z) - 1, z.shape[1]), dtype=complex)
            result[::2] = z
            return result

        out = self.roots[0]
        ref = replay(self.case, 560, out)
        half = replace(self.case, omega=OMEGA / 2)
        even = SimpleNamespace(x=repeat(out.x), displacement=repeat(out.displacement))
        twice = replay(half, 560, even, drive=2, difference=True)
        self.assertLessEqual(twice.fit_step, 1e-8)
        self.assertAlmostEqual(twice.radius, ref.radius**2, delta=1e-7)
        self.assertAlmostEqual(twice.growth, ref.growth, delta=1e-7)
        self.assertEqual(len(twice.events), 2 * len(ref.events))
        self.assertLess(np.linalg.norm(twice.displacement[1::2]), 1e-9)

    def test_release_into_stick_retains_the_shear_and_its_tangent(self):
        modes = ["open", "positive", "elastic", "negative", "open"]
        law = self.case.law(10)
        cycle = _Cycle(law, 1.42, 0.0, modes)
        state = np.arange(SIZE, dtype=float) * 0.0001
        z = cycle.lift(2, state, 0.4)
        self.assertGreater(z[-1], 0)
        self.assertAlmostEqual(z[-1], law.mu * (cycle.normal @ z))
        self.assertAlmostEqual(
            cycle.guards[1] @ z,
            cycle.rate @ z - law.mu * (cycle.normal @ cycle.matrices["positive"] @ z),
        )
        _, tangent, _, _ = cycle.segment(2, state, 0.4, 0.5)
        delta = np.cos(np.arange(SIZE))
        plus = cycle.segment(2, state + 1e-7 * delta, 0.4, 0.5)[0]
        minus = cycle.segment(2, state - 1e-7 * delta, 0.4, 0.5)[0]
        np.testing.assert_allclose((plus - minus) / 2e-7, tangent @ delta, atol=1e-9)
        with self.assertRaisesRegex(ValueError, "simultaneous"):
            _Cycle(law, 1.42, 0.0, ["open", "elastic", "open"])

    def test_two_orbits_at_nearby_stiffness_against_perturbed_flows(self):
        for impacts, out in zip((5, 4), self.roots, strict=True):
            row = diagnose(self.case, out.x, out.displacement, 560, difference=True)
            self.assertTrue(row["passed"], row)
            self.assertEqual(row["impacts"], impacts)
            self.assertLess(row["guard"], 1e-8)
            self.assertLess(row["closure"], 1e-9)
            self.assertLess(row["fd_fine"], 1e-5)
            self.assertLess(row["flow_error"], 1e-8)
            self.assertAlmostEqual(row["radius"], row["flow_radius"], delta=1e-8)
            self.assertAlmostEqual(row["radius"], row["fd_radius"], delta=1e-5)
            self.assertEqual(row["growth"] > 0, impacts == 5)

    def test_closed_but_invalid_four_contact_orbit_must_have_no_growth(self):
        out = self.roots[1]
        row = diagnose(self.case, out.x, out.displacement, self.case.target, samples=64)
        self.assertFalse(row["passed"])
        self.assertLess(row["closure"], 1e-9)
        self.assertIn("Invalid open", row["error"])
        self.assertGreater(row["gap_peak"], 0.1)
        self.assertAlmostEqual(row["gap_phase"], 4.35, delta=0.01)
        self.assertIsNone(row["growth"])
        self.assertIsNone(row["radius"])

    def test_invalid_gap_can_seed_a_separate_time_solution_only_after_recontact(self):
        four = self.roots[1]
        with self.assertRaisesRegex(ArithmeticError, "No resolved positive peak"):
            recontact(self.case, 560, four)
        recovered = recontact(self.case, 562.6, four, difference=True)
        self.assertEqual(sum(mode == "open" for mode, _ in recovered.events), 5)
        self.assertLess(recovered.phase, 1e-8)
        self.assertLess(recovered.closure, 1e-8)
        self.assertLess(recovered.flow_error, 1e-8)
        self.assertAlmostEqual(recovered.radius, 0.68445894, places=6)
        self.assertEqual(recovered.events[-2][0], "positive")
        # The original four-contact guess still fails its own test.
        self.assertFalse(diagnose(self.case, four.x, four.displacement, 562.6)["passed"])

    def test_grazing_is_distinct_from_the_five_contact_turn(self):
        before, limit, after = grazing(self.roots[1], 128)
        self.assertTrue(before["passed"])
        self.assertFalse(after["passed"])
        self.assertIsNone(limit["radius"])
        self.assertLess(abs(limit["gap_peak"]), 1e-8)
        widths = np.array([43, 38, 33, 28, 24, 22, 20, 18, 16, 14, 13, 12, 11, 10, 9, 8]) / 1000
        path = list(follow(self.roots[0], widths, samples=128))
        rejected = [r for r, _, _ in path if not r["passed"]]
        self.assertEqual(len(rejected), 1)
        self.assertLess(rejected[0]["stick"], 0)
        self.assertIsNone(rejected[0]["radius"])
        self.assertLess(limit["k"], 562.6)
        self.assertGreater(max(r["k"] for r, _, _ in path if r["passed"]), 562.6)
        pair = list(crossings(path, 562.6, samples=128, difference=True))
        a, b = [row for row, _, _ in pair]
        for row, cycle, u in pair:
            # 无预设切换时刻的定向差分，检验粘着记忆和连续机械扰动。
            phi = cycle.flow(u)
            direction = np.cos(np.arange(SIZE))
            direction /= np.linalg.norm(direction)
            step = 1e-7
            perturbed = []
            for sign in (1, -1):
                end, signs, cuts = integrate(u[:SIZE] + sign * step * direction, cycle.start, 562.6)
                self.assertEqual(signs, cycle.modes)
                self.assertEqual(len(cuts), len(signs) - 1)
                perturbed.append(end)
            plus, minus = perturbed
            np.testing.assert_allclose(
                (plus - minus) / (2 * step), phi @ direction, rtol=3e-5, atol=2e-6
            )
            phases = cycle.start + tau * np.arange(8192) / 8192
            values = np.full((len(phases), 2), np.nan)
            end, modes, edges = integrate(u[:SIZE], cycle.start, 562.6, samples=(phases, values))
            # Independent uniform FFT catches DC normalization, sign and phase errors.
            coeff = np.fft.rfft(values, axis=0)[:96] * (2 / len(values))
            coeff[0] *= 0.5
            coeff *= np.exp(-1j * cycle.start * np.arange(len(coeff)))[:, None]
            seed = spectrum(cycle, u, chain(4)[1], 95)
            np.testing.assert_allclose(seed, coeff, atol=1e-10, rtol=0)
            self.assertEqual(modes, cycle.modes)
            np.testing.assert_allclose(edges, u[cycle.n :], atol=1e-9, rtol=0)
            np.testing.assert_allclose(end, u[:SIZE], atol=1e-9, rtol=0)
            self.assertTrue(row["passed"], row)
            self.assertEqual(row["impacts"], 5)
            self.assertLess(row["fd_fine"], row["fd_coarse"])
            if row["stick"] == 0:
                # Seed directly from the time-domain spectrum to isolate the cut and the
                # recontact rule. This test does not exercise branch discovery.
                solver = ContactHarmonics(*chain(4))
                out = correct(solver, self.case.law(562.6), 95, seed)
                ref = replay(self.case, 562.6, out)
                self.assertAlmostEqual(row["radius"], ref.radius, delta=1e-7)
                self.assertLess(ref.phase, 1e-9)
                self.assertLess(ref.closure, 1e-9)
                np.testing.assert_allclose(ref.displacement, seed, rtol=0, atol=1e-10)
        self.assertGreater(a["stick"], 0)
        self.assertEqual(b["stick"], 0)
        self.assertGreater(a["radius"], 1)
        self.assertLess(b["radius"], 1)

    def test_branch_audit_requires_exactly_one_matching_schedule(self):
        def events(start, width=1.0):
            return (("open", start), ("positive", start + width))

        policy = AdaptiveContact((1, 3, 5))
        a, b = events(1.0), events(1.0008)
        overlap = _audit(policy, events(1.00039), a, b)
        self.assertEqual(overlap["branch_match"], "ambiguous")
        self.assertFalse(overlap["verified"])
        # Short slip durations can distinguish the two despite tiny phase offsets.
        a, b = events(1.0, 0.001), events(1.0005, 0.0011)
        self.assertTrue(_audit(policy, a, a, b)["verified"])
        self.assertEqual(_audit(policy, a, b, a)["branch_match"], "alternate")
        self.assertEqual(_audit(policy, events(1.0), a, b)["branch_match"], "neither")

    def test_duration_requires_descending_grid_and_the_five_contact_seed(self):
        with self.assertRaisesRegex(ValueError, "decreasing"):
            list(follow(self.roots[0], [0.03, 0.04]))
        with self.assertRaisesRegex(ValueError, "five contacts"):
            list(follow(self.roots[1], [0.03]))
