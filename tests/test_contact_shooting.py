"""Independent return map on a coupled 8-DOF chain with short slip intervals."""

import unittest
from math import tau

import numpy as np
from scipy.integrate import solve_ivp

from nhp.analysis import AdaptiveContact
from research.sparse_solvers.contact_branch import CASES, OMEGA, trace
from research.sparse_solvers.contact_duration import crossings, follow, grazing
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_refinement import _audit, spectrum
from research.sparse_solvers.contact_shooting import SIZE, _Cycle, _seed, diagnose


def integrate(initial, start, k, *, samples=None):
    """Independent DOP853 integration. Detect the next event without a prescribed phase."""
    fe, ports, loads = chain(4)
    vt, vn = ports.toarray().T
    K, C, L = fe.K.toarray(), fe.C.toarray(), loads.toarray()
    end, left, state = start + tau, start, initial
    mode, offset = "open", 0.0
    edges, modes = [], []
    sign = {"positive": 1, "negative": -1}

    def normal(s):
        return 0.15 + k * (vn @ s[:8])

    def shear(s):
        if mode == "open":
            return 0.0
        if mode == "elastic":
            return 2 * (vt @ s[:8]) + offset
        return sign[mode] * 0.3 * normal(s)

    def rhs(t, s):
        b = L @ np.array([np.cos(t), np.sin(t)]) - C @ s[8:] - K @ s[:8]
        b -= vt * shear(s) + vn * ((normal(s) if mode != "open" else 0) - 0.15)
        return np.concatenate((s[8:], b)) / OMEGA

    def switch(t, s):
        if mode == "elastic":
            # 入粘着时两个边界重合。The incoming zero is not a slip onset.
            return 1e-16 if t == left else 0.3 * normal(s) - abs(shear(s))
        return normal(s)

    def release(t, s):
        return sign[mode] * 2 * (vt @ s[8:]) - 0.3 * k * (vn @ s[8:])

    switch.terminal = release.terminal = True
    release.direction = -1
    for _ in range(40):
        modes.append(mode)
        switch.direction = 1 if mode == "open" else -1
        events = [switch, release] if mode in sign else [switch]
        sol = solve_ivp(
            rhs,
            (left, end),
            state,
            events=events,
            method="DOP853",
            dense_output=samples is not None,
            atol=3e-15,
            rtol=3e-13,
            max_step=0.0125 if mode == "open" else 0.002,
        )
        if not sol.success or sol.t[-1] <= left:
            raise ArithmeticError("Time integration did not advance")
        if samples is not None:
            phases, values = samples
            mask = (phases >= left) & (phases < sol.t[-1])
            if mask.any():
                values[mask] = (ports.T @ sol.sol(phases[mask])[:8]).T
        left, state = sol.t[-1], sol.y[:, -1]
        if sol.status == 0:
            return state, modes, edges
        edges.append(left)
        if mode == "open":
            speed = 2 * (vt @ state[8:])
            offset = -2 * (vt @ state[:8])
            if abs(speed) < 0.3 * k * (vn @ state[8:]):
                mode = "elastic"
            else:
                mode = "positive" if speed > 0 else "negative"
        elif mode == "elastic":
            mode = "positive" if shear(state) > 0 else "negative"
        elif len(sol.t_events[1]):
            offset = shear(state) - 2 * (vt @ state[:8])
            mode = "elastic"
        else:
            mode = "open"
    raise ArithmeticError("Unexpected number of events")


class ShootingTests(unittest.TestCase):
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

    def test_two_orbits_at_nearby_stiffness_against_perturbed_flows(self):
        for impacts, out in zip((5, 4), self.roots, strict=True):
            row = diagnose(self.case, out.x, out.displacement, 560, difference=True)
            self.assertTrue(row["passed"], row)
            self.assertEqual(row["impacts"], impacts)
            self.assertLess(row["guard"], 1e-8)
            self.assertLess(row["closure"], 1e-9)
            self.assertLess(row["fd_fine"], 1e-5)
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
