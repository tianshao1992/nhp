"""Independent checks for direct parameters, peak continuation and sensitivities."""

import unittest
from importlib import import_module

import numpy as np

from examples.peak_support import cubic_peak, damper, peak_sensitivity, waveform
from nhp import NewtonSolver
from nhp.analysis.resonance import solve_peak

fixed = import_module("examples.2004_direct_parameters.run")
response = import_module("examples.2005_response_sensitivity.run")
oscillator = import_module("examples.2006_direct_resonance.friction")
gap = import_module("examples.2006_direct_resonance.gap")
friction = import_module("examples.2008_peak_sensitivity.run")
duffing = import_module("examples.2009_peak_sensitivity.run")


class PeakExamples(unittest.TestCase):
    def test_stuck_parameter_limit(self):
        rows = list(fixed.parameter_curve(damper(preload=10000), "kx", 5, 10, 0.5, 12))
        self.assertEqual(rows[-1]["value"], 12)
        for row in rows:
            self.assertAlmostEqual(row["max_x"], row["stuck_exact"], places=8)

    def test_damping_blocks(self):
        p = damper(loss=True)
        w, h = 6.85, 1.0e-4
        a = p.matrix(p.scalar(w))
        self.assertAlmostEqual(float(a[0, 4, 5]), 3.2)
        diff = (p.matrix(p.scalar(w + h)) - p.matrix(p.scalar(w - h))) / (2 * h)
        np.testing.assert_allclose(diff, p.linear.get_DADw(p.scalar(w)), rtol=1e-9, atol=1e-9)

    def test_constant_load_derivatives(self):
        np.testing.assert_allclose(response.slip_limits(), [6.06258985, 10.15307856], atol=1e-7)
        p = damper()
        q = NewtonSolver(p, max_iter=40, max_err=1e-13).solve_w_X(7)
        for name in ("n0", "mu", "kx"):
            exact = response.derivatives(p, 7, q, name)
            fd = response.re_solve(p, 7, q, name, 0.0001)
            np.testing.assert_allclose(exact, fd, rtol=2e-5, atol=1e-6)

    def test_boundary_jump_tangent(self):
        # Include a regular crossing at θ=0, where 2π must not count twice.
        law = gap.PrintedStop(0.5, 30.0)
        for q in (np.array([0.5, 0, 0, 1, 0, 0]), np.array([0.2, 0.0, 2.0, 1.0, 0.2, 0.1])):
            v = np.array([0.1, 0, 0.05, -0.2, 0.1, 0.15])

            def projected(coefficients):
                return law.prepare_analytic(coefficients.reshape(-1, 2, 1), 512)

            h = 1e-5
            fd = (projected(q + h * v).force - projected(q - h * v).force).ravel() / (2 * h)
            np.testing.assert_allclose(projected(q).jacobian @ v, fd, rtol=2e-6, atol=1e-7)

    def test_energy_balance_and_cusp(self):
        limit = gap.first_harmonic_limit(10000.0, 10.0)
        self.assertLess(limit["residual"], 1e-8)
        self.assertAlmostEqual(limit["H1"], 62.5)
        self.assertLess(limit["max_x"], 11.0)
        p = damper(loss=True, drive=400, variation=320)
        left, _ = oscillator.harmonic_slope(p, 3.44972456, 2)
        right, _ = oscillator.harmonic_slope(p, 3.44972476, 2)
        self.assertGreater(left, 200.0)
        self.assertLess(right, -40.0)

    def test_harmonic_resonance_sensitivity(self):
        p = damper(loss=True)
        peak = solve_peak(NewtonSolver(p, max_iter=30), "n0", 300.0, 6.85)
        analytic = peak_sensitivity(p, peak.frequency, peak.coefficients, "n0", harmonic=1)
        fd = friction.check(damper(loss=True), peak, "n0")
        self.assertLess(analytic["curvature"], 0)
        self.assertAlmostEqual(analytic["domega_dp"], fd["fd_w"], places=7)
        self.assertAlmostEqual(analytic["dpeak_dp"], fd["fd_x"], places=7)

    def test_phase_chart_and_fold_derivative(self):
        one = duffing.sensitivity(1.0, 1)
        self.assertAlmostEqual(one["max_x"], 31.25, places=9)
        self.assertAlmostEqual(one["domega_dp"], one["exact_H1_dw"], places=7)
        self.assertAlmostEqual(one["dpeak_dp"], 0.0, places=7)
        p, w, q, residual = cubic_peak(30)
        self.assertLess(residual, 1e-8)
        self.assertAlmostEqual(w, 149.239983, places=5)
        self.assertAlmostEqual(waveform(p, q), 32.130957, places=5)
        check = duffing.sensitivity(3.0, 10)
        self.assertAlmostEqual(check["domega_dp"], check["fd_w"], places=5)
        self.assertAlmostEqual(check["dpeak_dp"], check["fd_x"], places=6)
