"""Independent time-domain shooting and Floquet checks for the three 10.3 rad/s orbits."""

import unittest
from math import tau

import numpy as np
from scipy.linalg import expm
from scipy.optimize import root

from demo.contact_peaks import build
from nhp import NewtonSolver
from nhp.contact_stability import contact_modes

W, KT, KN, N0, MU = 10.3, 30.0, 40.0, 300.0, 0.3
# 选在滑移或分离段内起算，剪力由当前状态确定。Start away from a switch.
# Seeds are [x, xdot, y, ydot, event phases ...], not prescribed solutions.
CLOSED = ("+", "stick", "-", "stick", "+")
SEPARATED = ("open", "stick", "+", "open")
CASES = [
    (4.5, CLOSED, [4.1, 1.9, -6.05, -34, 4.79, 5.38, 6.26, 10.68]),
    (0.0, SEPARATED, [-0.5, -18, -10.82, 116, 0.265, 3.875, 4.278]),
    (0.0, SEPARATED, [-1.83, -18, -13.18, 12, 1.295, 4.452, 4.876]),
]


def cycle(start, modes, initial, angles, samples=None):
    """Exact affine segments on [x, v, y, u, sin θ, cos θ, 1]."""
    state, left, traction = initial, start, 0.0
    guards = []
    for i, (mode, right) in enumerate(zip(modes, [*angles, start + tau])):
        a = np.zeros((7, 7))
        a[0, 1] = a[2, 3] = 1
        a[1, 0], a[3, 2] = -40, -80
        a[1, 1] = a[3, 3] = -0.4
        a[1, 4] = a[3, 4] = 100
        a[4, 5], a[5, 4] = W, -W
        if mode == "open":
            a[3, 6] = N0
        else:
            a[3, 2] -= KN
            if mode == "stick":
                # T = kₜ x + offset. Carry the shear force at the instant slip ends.
                offset = traction - KT * state[0]
                a[1, 0] -= KT
                a[1, 6] = -offset
            else:
                sign = 1 if mode == "+" else -1
                a[1, 2], a[1, 6] = -sign * MU * KN, -sign * MU * N0

        z = np.r_[state, np.sin(left), np.cos(left), 1]
        state = (expm(a * ((right - left) / W)) @ z)[:4]
        if samples is not None:
            phase = np.arange(len(samples)) * tau / len(samples)
            phase[phase < start] += tau
            keep = (left <= phase) & (phase < right)
            time = (phase[keep] - left) / W
            path = expm(time[:, None, None] * a) @ z
            samples[keep] = path[:, [0, 2]]
            normal = N0 + KN * path[:, 2]
            # Check the assumed contact sequence on the interior of each segment.
            np.testing.assert_array_less(normal if mode == "open" else -normal, 1e-8)
            if mode == "stick":
                np.testing.assert_array_less(abs(KT * path[:, 0] + offset), MU * normal + 1e-8)
            elif mode != "open":
                rate = sign * KT * path[:, 1] - MU * KN * path[:, 3]
                np.testing.assert_array_less(-rate, 1e-8)

        left = right
        if i + 1 == len(modes):
            break
        after = modes[i + 1]
        normal = N0 + KN * state[2]
        if "open" in (mode, after):
            guards.append(normal)  # separation or recontact
            traction = 0.0
        elif mode == "stick":
            bound = MU * normal if after == "+" else -MU * normal
            guards.append(KT * state[0] + offset - bound)
        else:
            traction = sign * MU * normal
            guards.append(KT * state[1] - sign * MU * KN * state[3])
    return guards, state


def solve(residual, seed):
    x = root(residual, seed, tol=1e-11).x
    np.testing.assert_allclose(residual(x), 0, atol=1e-8)
    return x


class ContactFlowTests(unittest.TestCase):
    def test_floquet_growth_against_perturbed_cycles(self):
        for branch, (start, modes, seed) in enumerate(CASES, 1):
            with self.subTest(branch=branch):
                reference = self.compare(start, modes, seed)
                self.assertEqual(reference[-1] > 0, branch == 2)

    def compare(self, start, modes, seed):
        def residual(z):
            guards, end = cycle(start, modes, z[:4], z[4:])
            return np.r_[end - z[:4], guards]

        z = solve(residual, seed)
        initial, angles = z[:4], z[4:]
        self.assertTrue(np.all(np.diff([start, *angles, start + tau]) > 0))
        samples = np.full((512, 2), np.nan)
        cycle(start, modes, initial, angles, samples)
        self.assertTrue(np.isfinite(samples).all())

        def advance(x):
            # 只重求事件，不能重新施加周期闭合。Perturb the initial state at fixed phase.
            phases = solve(lambda p: cycle(start, modes, x, p)[0], angles)
            return cycle(start, modes, x, phases)[1]

        def growth(step):
            columns = [advance(initial + d) - advance(initial - d) for d in step * np.eye(4)]
            phi = np.column_stack(columns) / (2 * step)
            return np.sort(np.log(abs(np.linalg.eigvals(phi))) * W / tau)

        reference = growth(5e-5)
        np.testing.assert_allclose(growth(1e-4), reference, atol=1e-6, rtol=0)
        # FFT is only a starting guess. Both HB orders re-solve the nonlinear equations.
        c = np.fft.rfft(samples, axis=0) / len(samples)
        c[1:] *= 2
        for h, tolerance in [(10, 2e-4), (40, 5e-6)]:
            hb = build(harmonics=h)
            guess = np.stack((c.real, -c.imag), axis=1)[: h + 1].ravel()
            q = NewtonSolver(hb, max_iter=20, max_err=1e-12).solve_w_X(W, X0=guess)
            blocks, _, _ = contact_modes(hb, W, q)
            rates = np.sort(np.concatenate([values.real for values, _ in blocks]))
            np.testing.assert_allclose(rates, reference, atol=tolerance, rtol=0)
        return reference
