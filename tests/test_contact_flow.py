"""Independent time-domain shooting and Floquet checks for contact orbits."""

import unittest
from functools import partial
from math import tau

import numpy as np
from scipy.linalg import expm
from scipy.optimize import root

from demo.contact_peaks import build
from nhp import NewtonSolver
from nhp.analysis.contact_stability import contact_growth, contact_modes

KT, KN, N0 = 30.0, 40.0, 300.0
# 选在滑移或分离段内起算，剪力由当前状态确定。Start away from a switch.
# Seeds are [x, xdot, y, ydot, event phases ...], not prescribed solutions.
CLOSED = ("+", "stick", "-", "stick", "+")
SEPARATED = ("open", "stick", "+", "open")
CASES = [
    (4.5, CLOSED, [4.1, 1.9, -6.05, -34, 4.79, 5.38, 6.26, 10.68]),
    (0.0, SEPARATED, [-0.5, -18, -10.82, 116, 0.265, 3.875, 4.278]),
    (0.0, SEPARATED, [-1.83, -18, -13.18, 12, 1.295, 4.452, 4.876]),
]


def cycle(omega, mu, n0, start, modes, initial, angles, samples=None):
    """Exact affine segments on [x, v, y, u, sin θ, cos θ, 1]."""
    state, left, traction = initial, start, 0.0
    guards = []
    for i, (mode, right) in enumerate(zip(modes, [*angles, start + tau])):
        a = np.zeros((7, 7))
        a[0, 1] = a[2, 3] = 1
        a[1, 0], a[3, 2] = -40, -80
        a[1, 1] = a[3, 3] = -0.4
        a[1, 4] = a[3, 4] = 100
        a[4, 5], a[5, 4] = omega, -omega
        # 仅补偿正的静预载。A negative preload represents an initial gap.
        a[3, 6] = max(n0, 0)
        if mode != "open":
            a[3, 6] -= n0
            a[3, 2] -= KN
            if mode == "stick":
                # T = kₜ x + offset. Carry the shear force at the instant slip ends.
                offset = traction - KT * state[0]
                a[1, 0] -= KT
                a[1, 6] = -offset
            else:
                sign = 1 if mode == "+" else -1
                a[1, 2], a[1, 6] = -sign * mu * KN, -sign * mu * n0

        z = np.r_[state, np.sin(left), np.cos(left), 1]
        state = (expm(a * ((right - left) / omega)) @ z)[:4]
        if samples is not None:
            phase = np.arange(len(samples)) * tau / len(samples)
            phase[phase < start] += tau
            keep = (left <= phase) & (phase < right)
            time = (phase[keep] - left) / omega
            path = expm(time[:, None, None] * a) @ z
            samples[keep] = path[:, [0, 2]]
            normal = n0 + KN * path[:, 2]
            # Check the assumed contact sequence on the interior of each segment.
            np.testing.assert_array_less(normal if mode == "open" else -normal, 1e-8)
            if mode == "stick":
                np.testing.assert_array_less(abs(KT * path[:, 0] + offset), mu * normal + 1e-8)
            elif mode != "open":
                rate = sign * KT * path[:, 1] - mu * KN * path[:, 3]
                np.testing.assert_array_less(-rate, 1e-8)

        left = right
        if i + 1 == len(modes):
            break
        after = modes[i + 1]
        normal = n0 + KN * state[2]
        if "open" in (mode, after):
            guards.append(normal)  # separation or recontact
            traction = 0.0
        elif mode == "stick":
            bound = mu * normal if after == "+" else -mu * normal
            guards.append(KT * state[0] + offset - bound)
        else:
            traction = sign * mu * normal
            guards.append(KT * state[1] - sign * mu * KN * state[3])
    return guards, state


def solve(residual, seed):
    x = root(residual, seed, tol=1e-11).x
    np.testing.assert_allclose(residual(x), 0, atol=1e-8)
    return x


class ContactFlowTests(unittest.TestCase):
    def test_signed_preload_against_shooting(self):
        for n0, seed in [
            (-150, [-1.33, -21.3, -18.87, -109, 2.49, 4.57, 5.02]),
            (0, [-1.55, -17.7, -26.65, 51, 1.49, 3.90, 4.32]),
        ]:
            with self.subTest(n0=n0):
                self.compare(0.0, SEPARATED, seed, omega=9.8, n0=n0)

    def test_open_and_stuck_limits(self):
        # 全分离时两轴增长率均为 −c/(2m)，重乘子也可判稳。
        # One period at the damped x natural frequency gives a repeated multiplier.
        omega = np.sqrt(40 - 0.2**2)
        model = build(n0=-1200)
        q = NewtonSolver(model).solve_w_X(omega)
        self.assertAlmostEqual(contact_growth(model, omega, q), -0.2, places=10)
        model = build(n0=4000)
        q = NewtonSolver(model).solve_w_X(omega)
        with self.assertRaisesRegex(ValueError, "memory state"):
            contact_growth(model, omega, q)

    def test_floquet_growth_against_perturbed_cycles(self):
        for branch, (start, modes, seed) in enumerate(CASES, 1):
            with self.subTest(branch=branch):
                _, growth = self.compare(start, modes, seed)
                self.assertEqual(growth > 0, branch == 2)

    def test_low_friction_peaks(self):
        # 在 H10 两个峰频处独立闭合周期。Keep frequency fixed for both HB orders.
        cases = [
            (
                10.28039858864,
                1,
                ("open", "-", "stick", "+", "open"),
                [-0.23, -16, -13.3, 116, 0.43, 1.17, 2.63, 4.31],
            ),
            (
                10.35113445441,
                -1,
                ("open", "stick", "+", "stick", "-", "open"),
                [-0.48, -15.5, -24.5, -36, 1.51, 2.13, 4.96, 5.09, 5.10],
            ),
        ]
        for omega, growth_sign, modes, seed in cases:
            with self.subTest(omega=omega):
                amplitude, growth = self.compare(0.0, modes, seed, omega=omega, mu=0.02)
                self.assertGreater(growth_sign * growth, 0)
                # 峰两侧分别重做射击。Check that both neighbouring amplitudes are smaller.
                for w in (omega - 0.001, omega + 0.001):
                    _, _, c = self.shoot(0.0, modes, seed, omega=w, mu=0.02)
                    self.assertLess(abs(c[1, 0]), amplitude)

    def shoot(self, start, modes, seed, *, omega, mu, n0=N0):
        propagate = partial(cycle, omega, mu, n0, start, modes)

        def residual(z):
            guards, end = propagate(z[:4], z[4:])
            return np.r_[end - z[:4], guards]

        z = solve(residual, seed)
        initial, angles = z[:4], z[4:]
        self.assertTrue(np.all(np.diff([start, *angles, start + tau]) > 0))
        # The final slip interval at low friction spans only 0.011 rad.
        samples = np.full((2048, 2), np.nan)
        propagate(initial, angles, samples)
        self.assertTrue(np.isfinite(samples).all())

        c = np.fft.rfft(samples, axis=0) / len(samples)
        c[1:] *= 2
        return initial, angles, c

    def compare(self, start, modes, seed, *, omega=10.3, mu=0.3, n0=N0):
        initial, angles, c = self.shoot(start, modes, seed, omega=omega, mu=mu, n0=n0)
        propagate = partial(cycle, omega, mu, n0, start, modes)

        def advance(x):
            # 只重求事件，不能重新施加周期闭合。Perturb the initial state at fixed phase.
            phases = solve(lambda p: propagate(x, p)[0], angles)
            return propagate(x, phases)[1]

        def growth(step):
            columns = [advance(initial + d) - advance(initial - d) for d in step * np.eye(4)]
            phi = np.column_stack(columns) / (2 * step)
            return np.sort(np.log(abs(np.linalg.eigvals(phi))) * omega / tau)

        reference = growth(5e-5)
        np.testing.assert_allclose(growth(1e-4), reference, atol=1e-6, rtol=0)
        # Each HB order re-solves the nonlinear equations from the shooting spectrum.
        for h, amp_tol, rate_tol in [(10, 2e-5, 2e-4), (40, 2e-7, 5e-6)]:
            hb = build(harmonics=h, mu=mu, n0=n0)
            guess = np.stack((c.real, -c.imag), axis=1)[: h + 1].ravel()
            q = NewtonSolver(hb, max_iter=20, max_err=1e-12).solve_w_X(omega, X0=guess)
            amplitude = float(q.reshape(-1, 2, 2)[1, :, 0].norm())
            self.assertAlmostEqual(amplitude, abs(c[1, 0]), delta=amp_tol)
            self.assertAlmostEqual(contact_growth(hb, omega, q), reference[-1], delta=rate_tol)
            if n0 <= 0:
                with self.assertRaisesRegex(ValueError, "positive preload"):
                    contact_modes(hb, omega, q)
                continue
            blocks, _, _ = contact_modes(hb, omega, q)
            rates = np.sort(np.concatenate([values.real for values, _ in blocks]))
            np.testing.assert_allclose(rates, reference, atol=rate_tol, rtol=0)
        return abs(c[1, 0]), reference[-1]
