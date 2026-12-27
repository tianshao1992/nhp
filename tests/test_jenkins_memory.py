"""Prescribed transient memory versus periodic force derivatives and structural Floquet modes."""

import unittest
from dataclasses import replace
from importlib import import_module
from math import acos, cos, exp, pi, sin, sqrt, tau

import numpy as np
from scipy.integrate import quad_vec
from scipy.linalg import expm
from scipy.optimize import linear_sum_assignment

from nhp.analysis.jenkins_memory import memory
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_reference import ReferenceError, _History
from nhp.harmonic.distributed import rotate

feedback = import_module("papers.2018_instability_boundary.jenkins_feedback")


class MemoryTests(unittest.TestCase):
    law = Law(1, 1, 1, 1, method="continuous", rtol=1e-11)
    circle = np.diag([0.0, 1.0, 1.0])
    axis = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])

    def test_static_family_is_invisible_without_the_mean(self):
        m = memory(0.5 * self.circle, self.law)
        self.assertEqual(m.state, "stick")
        np.testing.assert_array_equal(m.period, np.eye(2))
        self.assertEqual(m.observed_rank(), 2)
        self.assertEqual(m.observed_rank(component=1), 1)
        self.assertEqual(m.observed_rank(dc=False), 0)

    def test_reset_cut_within_a_separation(self):
        point = np.array([[-1.0, 1.0, 0.0], [0.0, 0.0, 1.3], [0.0, 0.0, 0.2]])
        m = memory(point, self.law)
        self.assertEqual(m.state, "reset")
        self.assertAlmostEqual(m.origin, pi)
        self.assertIsNone(m.loss)
        self.assertEqual(m.observed_rank(), 0)
        np.testing.assert_array_equal(m.period, 0)
        np.testing.assert_array_equal(m.shear, 0)

    def test_rotating_exact_angular_and_fourier_solution(self):
        a = 1.2
        alpha, gamma = acos(1 / a), sqrt(a * a - 1)
        m = memory(a * self.circle, self.law)
        self.assertEqual(m.state, "slip")
        self.assertAlmostEqual(m.loss, tau * gamma, places=10)
        self.assertEqual(m.observed_rank(), 1)

        def transverse(t):
            return np.array([-sin(t + alpha), cos(t + alpha)])

        t0 = transverse(0)
        exact = exp(-tau * gamma) * np.outer(t0, t0)
        np.testing.assert_allclose(m.period, exact, rtol=0, atol=1e-11)

        def force(t):
            projection = np.array([0.5, cos(t), sin(t)]) / pi
            return exp(-gamma * t) * np.outer(transverse(t), projection)

        coeff, _ = quad_vec(force, 0.0, tau)
        np.testing.assert_allclose(m.shear, coeff[:, :, None] * t0, rtol=0, atol=1e-10)

    def test_axial_measurement_misses_transverse_memory(self):
        m = memory(self.axis, self.law)
        self.assertAlmostEqual(m.radius, exp(-8), places=12)
        self.assertEqual(m.observed_rank(component=0), 0)
        self.assertEqual(m.observed_rank(component=1), 1)
        h = _History(self.axis, self.law, self.law.rtol, 64)
        eps = 1e-5
        # Tangential initial perturbations stay exactly on the Coulomb circle.
        plus = h.cycle(np.array([cos(eps), sin(eps)]), True)
        minus = h.cycle(np.array([cos(eps), -sin(eps)]), True)
        for i, expected in [(0, m.period), (2, m.shear)]:
            np.testing.assert_allclose(
                (plus[i] - minus[i]) / (2 * eps), expected[..., 1], rtol=0, atol=1e-9
            )

    def test_thin_observable_layer(self):
        a = 2000.0
        m = memory(a / 3 * self.axis, self.law)
        # ∫₀^{π/2} exp(−a sin θ) cos θ dθ = (1−exp(−a))/a. The rest is O(exp(−a)).
        self.assertAlmostEqual(m.shear[1, 1, 1], 1 / (pi * a), places=12)
        self.assertEqual(m.observed_rank(), 1)

    def test_ellipse_direction_changes_and_section_shift(self):
        q = np.diag([0.0, 1.1, 0.9])
        original = memory(q, self.law)
        moved = rotate(q, 0.6)
        m = memory(moved, self.law)
        self.assertAlmostEqual(m.radius, original.radius, places=9)
        self.assertLess(m.radius, 0.04 * exp(-m.loss))
        self.assertEqual(original.observed_rank(), 1)
        self.assertEqual(m.observed_rank(), 2)
        h = _History(moved, self.law, self.law.rtol, 64)
        h.slides = []
        h.solve()
        frame, path = h.slides[0]
        self.assertGreater(path.t[0], 0.1)
        radius, x, y = h.values(path.t[0])
        c = radius * frame[:, 0] - [x, y]
        h.slides = None
        eps = 1e-5
        # Keep the displacement fixed. Re-solving periodic closure would erase δc.
        for j, d in enumerate(eps * np.eye(2)):
            plus, minus = h.cycle(c + d, True), h.cycle(c - d, True)
            for i, expected in [(0, m.period), (2, m.shear)]:
                np.testing.assert_allclose(
                    (plus[i] - minus[i]) / (2 * eps), expected[..., j], rtol=0, atol=1e-8
                )

    def test_reject_grazing_switch_at_cut_and_invalid_data(self):
        q = self.circle.copy()
        q[0, 1] = 1.0
        for point in [
            q,
            self.circle,
            rotate(self.axis, -np.arcsin(1 / 3)),
            rotate(self.axis, pi / 2),
        ]:
            with self.assertRaises(ReferenceError):
                memory(point, self.law)
        with self.assertRaises(ValueError):
            memory(q, replace(self.law, mu=0))
        for bad in [q[:, :1], q[:, :2], q.astype(complex), np.full_like(q, np.nan)]:
            with self.assertRaises(ValueError):
                memory(bad, self.law)
        m = memory(self.axis, self.law)
        with self.assertRaises(ValueError):
            m.observed_rank(component=2)
        with self.assertRaises(ValueError):
            m.observed_rank(tol=0)


class FeedbackTests(unittest.TestCase):
    def test_decoupled_spectrum_in_a_rotating_frame(self):
        m = feedback.Model(coupling=0.0)
        # Q=[u,u_perp], z=Qᵀδx, w=Qᵀδv. The normal block drives this one unilaterally.
        J = np.array([[0.0, -1.0], [1.0, 0.0]])
        B = np.zeros((5, 5))
        B[:2, :2], B[:2, 2:4] = -J, np.eye(2)
        B[2:4, :2], B[2:4, 2:4] = -0.5 * np.eye(2), -J - m.c * np.eye(2)
        B[3, 4] = -m.radius
        B[4, 3:] = [m.law.kt / m.radius, -m.gamma]
        normal = np.array([[0.0, 1.0], [-1.0 - m.law.kn, -m.c]])
        exact = np.r_[np.linalg.eigvals(expm(tau * B)), np.linalg.eigvals(expm(tau * normal))]
        computed = np.linalg.eigvals(m.flow())
        distances = abs(exact[:, None] - computed)
        self.assertLess(distances[linear_sum_assignment(distances)].max(), 1e-9)

    def test_pressure_feedback_changes_stability_on_the_same_orbit(self):
        physical = feedback.Model()
        frozen = replace(physical, gain=0.0)
        for t in np.linspace(0, tau, 9):
            np.testing.assert_array_equal(physical.drive(t), frozen.drive(t))
        for m, expected in [(frozen, 0.9359514224), (physical, 1.3756619187)]:
            p = m.flow()
            self.assertAlmostEqual(abs(np.linalg.eigvals(p)).max(), expected, places=8)
            self.assertAlmostEqual(np.linalg.det(p), exp(-tau * (3 * m.c + m.gamma)), places=10)
            self.assertLess(abs(m.nonlinear(np.zeros(7))).max(), 1e-10)
            self.assertLess(abs(p - m.difference()).max(), 1e-8)
        self.assertLess(feedback.dominant(physical).real, -1.0)
        residual, sigma = physical.harmonic()
        self.assertLess(residual, 1e-10)
        self.assertGreater(sigma, 0.4)
        with self.assertRaises(ValueError):
            frozen.harmonic()

    def test_complex_and_minus_one_crossings(self):
        for build, lo, hi, expected in [
            (feedback.Model, 0.4, 0.5, -0.98807462046 + 0.15397579163j),
            (lambda g: feedback.Model(gain=g), 0.4, 0.6, -1.0),
        ]:
            x = feedback.boundary(build, lo, hi)
            critical = feedback.dominant(build(x))
            self.assertAlmostEqual(critical.real, expected.real, places=8)
            self.assertAlmostEqual(abs(critical.imag), expected.imag, places=8)
            self.assertLess(abs(feedback.dominant(build(x - 1e-4))), 1.0)
            self.assertGreater(abs(feedback.dominant(build(x + 1e-4))), 1.0)
            if expected.imag:
                p = build(x).flow()
                for sign in [1.0, -1.0]:
                    self.assertGreater(abs(np.linalg.det(np.eye(7) + sign * p)), 0.01)
                residual, sigma = build(x).harmonic()
                self.assertLess(residual, 1e-10)
                self.assertGreater(sigma, 0.4)

    def test_out_of_domain_paths_are_refused(self):
        for options in [{"amplitude": 2.0}, {"coupling": 0.8}, {"gain": 1.1}, {"c": 0.0}]:
            with self.assertRaises(ValueError):
                feedback.Model(**options)
        m = feedback.Model()
        for i in (2, 4):
            y = m.state(0)
            y[i] = -3.0
            with self.assertRaises(ArithmeticError):
                m.system(0.0, y)
