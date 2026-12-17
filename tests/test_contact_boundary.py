"""Verify lift-off closure and the normal Floquet block independently in physical coordinates."""

import unittest
from math import tau

import numpy as np
from scipy.integrate import solve_ivp

from demo.contact_boundary import boundary, cusp_points, cycle, diagnostics, grazing_points
from examples.stability_support import checked_root


def integrate(x, n0, ky):
    w, phase, speed, _ = x
    initial = np.r_[-n0 / ky, speed, np.eye(2).ravel()]

    def rhs(t, state):
        y, v = state[:2]
        normal = max(0.0, n0 + ky * y)
        acc = 100 * np.sin(w * t + phase) - 0.4 * v - 80 * y - normal + n0
        j = np.array([[0, 1], [-80 - (ky if normal > 0 else 0), -0.4]])
        return np.r_[v, acc, (j @ state[2:].reshape(2, 2)).ravel()]

    period = tau / w
    sol = solve_ivp(
        rhs, (0, period), initial, method="DOP853", rtol=1e-11, atol=1e-12, max_step=period / 64
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    end = sol.y[:, -1]
    return end[:2] - initial[:2], end[2:].reshape(2, 2)


def count_openings(row, w):
    """在邻频重求周期初值 / Shoot in physical coordinates without assuming an event sequence."""
    n0, ky = row["n0"], row["ky"]

    def rhs(t, state):
        y, v = state
        force = 100 * np.sin(w * t + row["phase"]) + n0 - max(0, n0 + ky * y)
        return v, force - 0.4 * v - 80 * y

    def shoot(initial):
        sol = solve_ivp(
            rhs,
            (0, tau / w),
            initial,
            method="DOP853",
            rtol=2e-11,
            atol=1e-12,
            max_step=0.018 / w,
            events=lambda t, state: n0 + ky * state[0],
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol

    seed = [-n0 / ky, row["speed"]]
    initial, _ = checked_root(lambda x: shoot(x).y[:, -1] - x, seed, tol=1e-8)
    return np.count_nonzero(shoot(initial).y_events[0][:, 1] < 0)


class ContactBoundaryTests(unittest.TestCase):
    def test_invalid_parameters(self):
        for args in (dict(ky=0), dict(n0=-1), dict(target=np.nan)):
            with self.assertRaises(ValueError):
                boundary([10.40, 5.67, 50, 5.1], **args)

    def test_two_openings_between_grazings(self):
        frequencies = (3.34864812, 3.36151882, 4.99331959, 5.10512975)
        for i, (row, w) in enumerate(zip(grazing_points(), frequencies, strict=True)):
            with self.subTest(omega=w):
                self.assertAlmostEqual(row["omega"], w, places=7)
                self.assertLess(row["defect"], 1e-9)
                self.assertEqual(row["event"], ("split", "merge")[i % 2])
                counts = [count_openings(row, row["omega"] + dw) for dw in (-1e-4, 1e-4)]
                self.assertEqual(counts, [1, 2] if i % 2 == 0 else [2, 1])

    def test_fold_mergers_on_both_parameter_slices(self):
        # The signed step points towards the side with two distinct folds.
        cases = [
            ("n0", 158.76547990, 9.98095754, 0.25),
            ("n0", 731.89633945, 10.81213077, -1.0),
            ("ky", 23.40241346, 9.86678150, 0.05),
        ]
        rows = cusp_points()
        self.assertEqual(len(rows), len(cases))
        for row, (axis, value, frequency, step) in zip(rows, cases):
            with self.subTest(axis=axis, value=value):
                self.assertEqual(row["axis"], axis)
                self.assertAlmostEqual(row[axis], value, places=6)
                self.assertAlmostEqual(row["omega"], frequency, places=7)
                self.assertLess(row["defect"], 1e-9)
                self.assertLess(abs(row["growth"]), 1e-8)
                self.check_neighbourhood(row, step)

    def check_neighbourhood(self, row, step):
        # At fixed α solve only the three trajectory conditions, without imposing neutrality.
        seed = [row["omega"], row["phase"], row["speed"]]
        alpha = tau * (1 - row["open_fraction"])
        # Independently propagate the physical state and variational equations for a full period.
        error, phi = integrate([*seed, alpha], row["n0"], row["ky"])
        np.testing.assert_allclose(error, 0, atol=1e-7)
        self.assertLess(abs(np.linalg.det(phi - np.eye(2))), 1e-7)
        self.assertLess(abs(phi[0, 1]), 1e-7)

        for direction in (-1, 1):
            parameters = {name: row[name] for name in ("n0", "ky")}
            parameters[row["axis"]] += direction * step
            starts, growth = [], []
            for angle in [alpha - 0.08, alpha, alpha + 0.08]:

                def closure(state):
                    return cycle(np.r_[state, angle], **parameters)[0]

                state, error = checked_root(closure, seed, tol=1e-9)
                point = np.r_[state, angle]
                starts.append(point)
                growth.append(diagnostics(point, **parameters, defect=error)["growth"])
            self.assertLess(growth[0], 0)
            self.assertLess(growth[2], 0)
            self.assertGreater(direction * growth[1], 0)
            if direction > 0:
                left, right = [boundary(x, **parameters)[0] for x in starts[::2]]
                self.assertLess(left[3], alpha)
                self.assertGreater(right[3], alpha)
                self.assertGreater(right[0] - left[0], 1e-5)

    def test_two_neutral_boundaries(self):
        for seed, frequency in [
            ([10.40, 5.67, 50, 5.1], 10.39581125),
            ([10.26, 0.81, 207, 3.68], 10.25934156),
        ]:
            x, row = boundary(seed)
            self.assertAlmostEqual(row["omega"], frequency, places=7)
            self.assertGreater(row["open_fraction"], 0.15)
            defect, direct = integrate(x, 300, 40)
            _, transition = cycle(x, 300, 40)
            np.testing.assert_allclose(defect, 0, atol=1e-7)
            np.testing.assert_allclose(transition, direct, atol=1e-6, rtol=1e-7)
            self.assertLess(abs(np.linalg.det(direct - np.eye(2))), 1e-6)

    def test_nonzero_targets_and_liouville_identity(self):
        for target in (-0.1, 0.1):
            x, row = boundary([10.40, 5.67, 50, 5.1], target=target)
            self.assertAlmostEqual(row["growth"], target, places=7)
            _, phi = cycle(x, 300, 40)
            self.assertAlmostEqual(np.linalg.det(phi), np.exp(-0.4 * tau / x[0]), places=10)
