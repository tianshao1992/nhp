"""Validate the lower grazing chart against a closed form, event integrals and the ODE."""

import unittest
from dataclasses import replace
from math import cos, pi, sin
from unittest.mock import patch

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from research.stiff_contact import grazing as hb
from research.stiff_contact import grazing_time as td


class GrazingWindowTests(unittest.TestCase):
    def test_free_solution_and_threshold(self):
        for w in (0.5, 4.0, 5.49, hb.GRAZE):
            point = hb.section(15, w)
            self.assertEqual(point.half_width, 0)
            self.assertLessEqual(np.hypot(*point.q[2:4]), 10.0 + 5.0e-14)
            np.testing.assert_array_equal(point.force, 0.0)
            self.assertLess(point.check(hb.problem(15))[0], 1.0e-9)
        self.assertAlmostEqual(np.hypot(*point.q[2:4]), 10.0, places=12)
        self.assertAlmostEqual(hb.GRAZE, 5.499541794404631, places=13)

    def test_h1_cap_matches_integral_and_load(self):
        w = hb.GRAZE + 1.0e-4
        q = hb.section(1, w)
        p = q.half_width
        a = np.hypot(*q.q[2:])
        self.assertAlmostEqual(q.q[0] + a * cos(p), 10.0, places=12)
        f0 = hb.STOP * a * (sin(p) - p * cos(p)) / pi
        f1 = hb.STOP * a * (p - sin(p) * cos(p)) / pi
        self.assertAlmostEqual(q.force[0], f0, delta=5.0e-11)
        self.assertAlmostEqual(np.hypot(*q.force[2:]), f1, delta=5.0e-11)
        self.assertAlmostEqual(40 * q.q[0] + f0, 0.0, delta=5.0e-11)
        self.assertAlmostEqual(np.hypot((40 - w * w) * a + f1, 0.4 * w * a), 100.0, delta=5.0e-11)

    def test_fixed_frequency_projection_and_truncation(self):
        for offset in (1.0e-4, 1.0e-7, 1.0e-9):
            a, b, c = hb.compare(hb.GRAZE + offset)
            for row in (a, b, c):
                self.assertLess(row["event_residual"], 1.0e-8)
                self.assertLess(row["projection_error"], 1.0e-8)
                self.assertLess(row["quadrature_dq"], 1.0e-10)
                self.assertGreater(row["orbit_radius"], 1.0)
                self.assertEqual(row["omega"], hb.GRAZE + offset)
            self.assertGreater(a["relative_mean_error"], b["relative_mean_error"])
            self.assertGreater(b["relative_mean_error"], c["relative_mean_error"])
            self.assertGreater(c["relative_mean_error"], 0.01)
            self.assertLess(c["relative_mean_error"], 0.013)
        (free,) = hb.compare(0.5, (15,))
        self.assertIsNone(free["relative_mean_error"])
        self.assertIsNone(free["orbit_radius"])

    def test_independent_time_integration_and_floquet_spectrum(self):
        w = td.GRAZE + 1.0e-4
        res = td.orbit(w)
        half = res.half_width / w
        period = 2 * pi / w

        def rhs(t, state, k):
            x, v, impulse, *directions = state
            force = 100 * sin(w * t + res.center - res.half_width)
            dynamics = np.array([[0.0, 1.0], [-40.0 - k, -0.4]])
            flow = dynamics @ np.reshape(directions, (2, 2))
            return np.r_[v, force - 0.4 * v - 40 * (x + 10) - k * x, k * x, flow.ravel()]

        def switch(t, state, k):
            return state[0] if k else state[1]

        # Integrate each smooth variational system up to the next detected event.
        # Neither the exit time nor the return time is supplied to the integrator.
        initial = np.r_[0.0, res.velocity, 0.0, np.eye(2).ravel()]
        state = initial.copy()
        t = 0.0
        switch.terminal = True
        for k, stop, dt in [
            (td.STOP, 0.001, 1.0e-5),
            (0.0, period + 0.01, period / 200),
        ]:
            switch.direction = -1
            sol = solve_ivp(
                rhs,
                (t, stop),
                state,
                method="DOP853",
                rtol=2.0e-12,
                atol=1.0e-14,
                max_step=dt,
                args=(k,),
                events=switch,
                dense_output=True,
            )
            self.assertEqual(sol.status, 1, sol.message)
            t = sol.t[-1]
            if not k:
                # A long free step can skip BOTH crossings of the short interval.
                # Bracket the first return with the free displacement maximum.
                t = brentq(lambda x: sol.sol(x)[0], 0.5 * period, t)
            state = sol.sol(t)
            self.assertAlmostEqual(t, 2 * half if k else period, delta=1.0e-10)
        np.testing.assert_allclose(state[:2], initial[:2], rtol=0.0, atol=1.0e-9)
        self.assertAlmostEqual(state[2] / period, res.mean_force, delta=1.0e-10)
        m = state[3:].reshape((2, 2))
        self.assertAlmostEqual(max(abs(np.linalg.eigvals(m))) / res.radius, 1.0, delta=1.0e-7)
        self.assertLess(res.minus_one, 0.0)
        self.assertGreater(res.radius, 900.0)

    def test_rejects_wrong_geometry_and_force(self):
        w = hb.GRAZE + 1.0e-4
        point = hb.section(21, w)
        p = hb.problem(21)
        with self.assertRaisesRegex(ArithmeticError, "span"):
            replace(point, center=point.center + 0.1).check(p)
        with self.assertRaisesRegex(ArithmeticError, "Reaction"):
            replace(point, force=2 * point.force).check(p)
        with self.assertRaisesRegex(ArithmeticError, "single"):
            hb._single_window(np.array([0.0, 1.0, 5.0, 0.0, 0.0]), 2, 0.1)
        with self.assertRaisesRegex(ArithmeticError, "entry"):
            td._verify_signs(w, point.half_width, np.zeros(6), np.zeros(6))

    def test_outside_window_and_unresolved_contact(self):
        for w in (0.0, -1.0, np.nan, np.inf, hb.GRAZE + 1.0e-14, hb.GRAZE + 0.001):
            with self.assertRaises(ValueError):
                hb.section(7, w)
            with self.assertRaises(ValueError):
                td.orbit(w)
        for order in (0, -1, 2.5, True, 65):
            with self.assertRaises(ValueError):
                hb.section(order, hb.GRAZE)
        with self.assertRaises(ValueError):
            hb.section(15, hb.GRAZE, quadrature=1)
        with patch.object(td.np.linalg, "det", return_value=np.nan):
            with self.assertRaisesRegex(ArithmeticError, "determinant"):
                td.orbit(hb.GRAZE + 1.0e-4)
