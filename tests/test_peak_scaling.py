"""Check peak acceptance against unit changes, absent harmonics and Duffing roots."""

import math
import unittest

import torch

from nhp import (
    ArcLengthSolver,
    HarmonicBalance,
    HarmonicLoad,
    HBConfig,
    Model,
    NewtonSolver,
    PeakTrack,
    SolverError,
)
from nhp.analysis.resonance import check_maximum, solve_peak
from nhp.forces import Cubic

OMEGA = math.sqrt(40 - 0.4**2 / 2)
AMPLITUDE = 1 / math.hypot(40 - OMEGA**2, 0.4 * OMEGA)


def oscillator(*, units=1.0, force=1.0, dc=0.0, order=2, method="analytic", load=None):
    return HarmonicBalance(
        Model(K=40 * units, C=0.4 * units, M=units, device="cpu"),
        HarmonicLoad((0,), sine=force, dc=dc) if load is None else load,
        Cubic((0,), k=1.0),
        HBConfig(order, 64, method),
    )


class PeakScalingTests(unittest.TestCase):
    def test_linear_resonance_ignores_units_and_unrelated_static_response(self):
        for method in ("analytic", "ad"):
            for s, dc, seed in [(1.0, 0, 6.21), (1e6, 0, 6.21), (1.0, 4e6, 6.25)]:
                with self.subTest(method=method, scale=s, dc=dc):
                    p = oscillator(units=s, dc=dc, method=method)
                    (pt,) = PeakTrack("k", 0.0, 0.0, seed).solve(p)
                    self.assertAlmostEqual(pt.frequency.item(), OMEGA, places=9)
                    self.assertAlmostEqual(s * pt.amplitude, AMPLITUDE, places=10)
                    self.assertGreater(pt.info.iterations, 0)
                    self.assertEqual(p.fn.k, 1.0)
                    check_maximum(NewtonSolver(p), "k", pt, dw=0.001)

    def test_large_dc_cannot_mask_a_force_imbalance_at_the_exact_frequency(self):
        p = oscillator(dc=4e6).with_parameters(k=0)
        solver = NewtonSolver(p, max_err=1e-9)
        q = solver.solve_w_X(OMEGA)
        q[:, 2:4] *= 1.001
        pt = solve_peak(solver, "k", 0, OMEGA, q)
        self.assertGreater(pt.info.iterations, 0)
        self.assertAlmostEqual(pt.amplitude, AMPLITUDE, places=10)

    def test_weighted_arc_matches_single_harmonic_duffing_at_every_parameter(self):
        # x = s q. Cubic stiffness in the q coordinate is k s³.
        for method in ("analytic", "ad"):
            s = 1e6
            points = PeakTrack(
                "k",
                0.0,
                3 * s**3,
                6.21,
                weight=s,
                weight_p=s**-3,
                weight_w=1,
                arc_len=0.85,
            ).solve(oscillator(units=s, order=1, method=method))
            self.assertGreater(len(points), 2)
            self.assertEqual(points[-1].parameter, 3 * s**3)
            prev = -1
            for point in points:
                k = point.parameter / s**3
                self.assertGreater(k, prev)
                prev = k
                b = 40 - 0.4**2 / 4
                a2 = 2 / (0.4**2 * (b + math.sqrt(b**2 + 3 * k / 0.4**2)))
                w = math.sqrt(40 - 0.4**2 / 2 + 0.75 * k * a2)
                self.assertAlmostEqual(point.frequency.item(), w, places=8)
                self.assertAlmostEqual(point.amplitude * s, math.sqrt(a2), places=9)

    def test_absent_linear_seed_bootstraps_h3_at_requested_parameter(self):
        # Independent H=3 odd-harmonic cubic convolution, scalar root of d(log A3)/dw.
        for method in ("analytic", "ad"):
            p = oscillator(order=3, method=method)
            solver = NewtonSolver(p, max_iter=24, max_err=1e-9)
            pt = solve_peak(solver, "k", 0.001, 6.25 / 3, harmonic=3)
            self.assertAlmostEqual(pt.frequency.item(), 2.10765278569874, places=9)
            self.assertAlmostEqual(pt.amplitude / 2.196721921695745e-9, 1, places=8)
            check_maximum(solver, "k", pt, dw=0.001)

    def test_weak_harmonic_is_not_rejected_relative_to_a_stronger_neighbor(self):
        class Load(HarmonicLoad):
            def get_f(self, w):
                f = super().get_f(w)
                f.reshape(self.Nh, 2, self.Nf)[2, 1, 0] = 1e-18
                return f

        p = oscillator(load=Load((0,), sine=1.0))
        pt = solve_peak(NewtonSolver(p), "k", 0.0, 6.25 / 2, harmonic=2)
        self.assertAlmostEqual(pt.frequency.item(), OMEGA / 2, places=8)
        self.assertAlmostEqual(pt.amplitude * 1e18, AMPLITUDE, places=9)

    def test_zero_or_unrepresentable_targets_clear_previous_success(self):
        p = oscillator()
        n = NewtonSolver(p)
        q = n.solve_w_X(6.25)
        self.assertTrue(n.last_info.converged)
        for amplitude in (0.0, 1e-160, 1e200):
            seed = torch.zeros_like(q)
            seed[:, 4] = amplitude
            with self.assertRaisesRegex(SolverError, "target harmonic") as err:
                n.solve_w_p_X(3.125, 0, "k", X0=seed, harmonic=2)
            self.assertIs(err.exception.info, n.last_info)
            self.assertFalse(n.last_info.converged)
        arc = ArcLengthSolver(p, 0.1)
        with self.assertRaisesRegex(SolverError, "target harmonic"):
            arc.solve_w_p_X(OMEGA, 0, torch.zeros_like(q), "k")
        self.assertIsNone(arc.last_tangent)
        self.assertFalse(arc.last_info.converged)

    def test_fixed_frequency_bootstrap_retains_failure_diagnostics(self):
        p = oscillator()
        n = NewtonSolver(p, max_iter=0)
        with self.assertRaisesRegex(SolverError, "iteration limit") as err:
            n.solve_w_p_X(6.21, 0, "k", X0=torch.zeros(p.size))
        self.assertIs(err.exception.info, n.last_info)
        self.assertAlmostEqual(n.last_info.residual_norm, 1.0)
        self.assertFalse(n.last_info.converged)

    def test_large_seed_cannot_mask_a_vanishing_final_response(self):
        seed = NewtonSolver(oscillator().with_parameters(k=0)).solve_w_X(6.21)
        solver = NewtonSolver(oscillator(force=0), max_iter=24, max_err=1e-9)
        with self.assertRaises(SolverError):
            solver.solve_w_p_X(6.21, 0, "k", X0=seed)
        self.assertFalse(solver.last_info.converged)
        solver = NewtonSolver(oscillator(force=1e-14), max_iter=24, max_err=1e-9)
        point = solve_peak(solver, "k", 0, 6.21, torch.zeros_like(seed))
        self.assertAlmostEqual(point.frequency.item(), OMEGA, places=9)
        self.assertAlmostEqual(point.amplitude * 1e14, AMPLITUDE, places=10)
