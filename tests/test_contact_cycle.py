"""Event force observables against closed forms and independent time marching."""

import unittest
from dataclasses import astuple
from math import acos, pi, sqrt
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import quad

from nhp.analysis import contact_cycle, harmonic_work
from nhp.analysis.contact_cycle import _error_energy, _values
from nhp.fem import ContactHarmonics
from nhp.forces import Friction
from nhp.forces.analytic.fourier import IntervalAction, basis
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_order import _work, study


def law(n0):
    return Friction((0, 1), 2, 1, n0, 0.5, integration="event")


class ContactCycleTests(unittest.TestCase):
    def test_off_grid_evaluation_keeps_dc_top_mode_and_wrapped_phases(self):
        rng = np.random.default_rng(41)
        nh = 512
        c = rng.normal(size=2 * nh) / nh
        c[0], c[1], c[-1] = 0.17, 1e6, 1.0
        # Half-grid ties exercise the largest Taylor offsets, including a wrap at 2π.
        phase = (np.arange(-2, 4100, 7) + 0.5) * (2 * pi / (8 * nh))
        expected = basis(phase, nh) @ c
        with patch("nhp.analysis.contact_cycle.basis", side_effect=AssertionError):
            actual = _values(phase, c)
        assert_allclose(actual, expected, rtol=0, atol=1.1e-12)

    def test_cancelled_panel_energy_against_a_closed_form_tail(self):
        # A small high-frequency term competes with sin(θ/2)^24 on |θ|<0.4.
        # The binomial envelope is tiny here. The odd cross term integrates to zero.
        from math import comb

        nh = 256
        c = np.zeros(2 * nh)
        c[0] = comb(24, 12) / 2**24
        for h in range(1, 13):
            c[2 * h] = 2 * (-1) ** h * comb(24, 12 + h) / 2**24
        c[-1] = 1e-7
        a, b = -0.4, 0.4
        power = quad(lambda t: np.sin(t / 2) ** 48, a, b, epsabs=1e-40)[0]
        power += 1e-14 * (b - np.sin(510 * b) / 510)
        energy = _error_energy(c, IntervalAction(nh, a, b), a, b)
        assert_allclose(energy, power / (2 * pi), rtol=1e-8, atol=0)

    def test_work_by_harmonic_sign_order_and_phase(self):
        d = np.array([1.0, 1.0, -2j])
        f = np.array([7.0, 1j, -0.25])
        # cos θ against −sin θ and 2 sin 2θ against −cos 2θ / 4.
        expected = np.array([0.0, pi, -pi])
        assert_allclose(harmonic_work(d, f), expected)
        phase = np.exp(0.94j * np.arange(3))
        values = harmonic_work(np.c_[d, d * phase], np.c_[f, f * phase])
        assert_allclose(values, np.c_[expected, expected], atol=1e-14)
        for bad in ([], [1j, 2, 3], f[:2], f[:, None], f * np.nan):
            with self.assertRaises(ValueError):
                harmonic_work(d, bad)

    def test_opposite_work_errors_can_cancel_in_the_cycle_total(self):
        # Deliberately unbalanced pair. The two individual work errors sum to zero.
        d = np.array([[0.0], [1.0], [-2j]])
        out = SimpleNamespace(x=d, displacement=d, reaction=np.array([[0.0], [1j], [-0.25]]))
        fe = SimpleNamespace(C=np.zeros((1, 1)))
        cycle = SimpleNamespace(loss=0, normal_work=0)
        metrics = _work(fe, np.eye(1), 1, np.ones(1), out, cycle)
        self.assertEqual(metrics["work_defect"], 0)
        self.assertAlmostEqual(metrics["harmonic_defect"], pi)

    def test_high_order_slip_transition_needs_no_additional_factorization(self):
        from nhp import HBConfig

        solver = ContactHarmonics(*chain(4))
        law = Friction((0, 1), 2, 4, 0.35, 0.3, integration="event")
        b = np.zeros((24, 2), complex)
        b[1] = [1, -1j]
        cfg = HBConfig(23, 128, "analytic")
        result = solver.solve(2.1, b, law, cfg, seed_order=3, reuse_state=True)
        self.assertEqual(result.factorizations, 24)
        self.assertLess(result.residual, 1e-10)
        low = solver.solve(2.1, b[:2], law, HBConfig(1, 128, "analytic"))
        manual = np.pad(low.displacement, ((0, 22), (0, 0)))
        check = solver.solve(2.1, b, law, cfg, initial=manual)
        self.assertEqual(solver.factorizations, 24)
        assert_allclose(result.x, check.x, atol=1e-10)
        self.assertAlmostEqual(contact_cycle(law, result.displacement).normal_peak, 0.6318536366)

    def test_constant_load_jenkins_loop_and_stick(self):
        for n0 in (1.0, 6.0):
            result = contact_cycle(law(n0), [[0, 0], [1, 0]])
            limit = 0.5 * n0
            self.assertAlmostEqual(result.normal_peak, n0)
            self.assertAlmostEqual(result.shear_peak, min(2.0, limit))
            self.assertAlmostEqual(result.loss, 4 * limit * max(1 - limit / 2, 0))
            self.assertLess(result.normal_tail_rms, 1e-14)
            if n0 == 6:
                self.assertEqual(result.sliding_fraction, 0)
                self.assertLess(result.shear_tail_rms, 1e-14)
            else:
                self.assertAlmostEqual(result.sliding_fraction, 2 / 3)
        self.assertEqual(contact_cycle(law(2), [[0, 0]]).normal_peak, 2)
        empty = contact_cycle(law(-2), [[0, 0], [2, 1]])
        self.assertEqual(empty.open_fraction, 1)
        self.assertEqual(empty.shear_tail_rms + empty.normal_tail_rms + empty.loss, 0)

    def test_half_wave_tail_and_pulse_without_sampling(self):
        result = contact_cycle(law(0), [[0, 0], [0, 1]])
        self.assertAlmostEqual(result.normal_peak, 1)
        self.assertAlmostEqual(result.open_fraction, 0.5)
        # N = max(cos θ, 0), mean square 1/4, DC 1/π, cosine coefficient 1/2.
        self.assertAlmostEqual(result.normal_tail_rms, sqrt(1 / 4 - 1 / pi**2 - 1 / 8))
        n0 = -1.0 + 1e-9
        angle = acos(-n0)
        result = contact_cycle(law(n0), [[0, 0], [0, 1]])

        def force(t):
            return (1.0 + n0) - 2 * np.sin(t / 2) ** 2

        power = quad(lambda t: force(t) ** 2, 0, angle)[0] / pi
        dc = quad(force, 0, angle)[0] / pi
        first = 2 * quad(lambda t: force(t) * np.cos(t), 0, angle)[0] / pi
        assert_allclose(result.normal_tail_rms, sqrt(power - dc**2 - first**2 / 2), rtol=1e-6)

    def test_phase_shift_and_sampled_hysteresis(self):
        d = np.array([[0, 0], [0.2 - 0.4j, 0.5 + 0.3j], [-0.8j, 1.1], [0.1, -0.6j]])
        cycle = contact_cycle(law(0.12), d)
        k = np.arange(len(d))
        shifted = contact_cycle(law(0.12), np.exp(1.14j * k[:, None]) * d)
        assert_allclose(astuple(cycle), astuple(shifted), atol=1e-12)

        # March an independent return map for two cycles. Separation resets history.
        theta = np.arange(32768) * (2 * pi / 32768)
        phi = np.exp(1j * np.outer(theta, k))
        x, y = (phi @ d).real.T
        normal = np.maximum(0.12 + y, 0)
        shear = np.empty_like(x)
        last = 0.0
        for _ in range(2):
            for i in range(len(x)):
                bound = normal[i] / 2
                dx = x[i] - x[i - 1]
                if normal[i - 1] == 0 and normal[i] > 0:
                    # Interpolate the zero-load crossing. No spring extension before recontact.
                    dx *= normal[i] / (y[i] - y[i - 1])
                last = min(max(last + 2 * dx, -bound), bound)
                shear[i] = last
        force = np.column_stack((shear, normal))
        work = np.pi * 2 * np.mean(force * (phi @ (1j * k[:, None] * d)).real, axis=0)
        proj = 2 * (phi.conj().T @ force) / len(theta)
        proj[0] *= 0.5
        tail = np.sqrt(np.mean((force - (phi @ proj).real) ** 2, axis=0))
        assert_allclose([cycle.shear_peak, cycle.normal_peak], abs(force).max(axis=0), atol=2e-4)
        assert_allclose([cycle.loss, cycle.normal_work], work, atol=1e-7)
        assert_allclose([cycle.shear_tail_rms, cycle.normal_tail_rms], tail, atol=1e-8)
        self.assertGreater(cycle.loss, 0)
        self.assertAlmostEqual(cycle.open_fraction, np.mean(normal == 0), delta=1e-4)

    def test_invalid_inputs(self):
        for d in ([], [1, 2], [[1]], [[1j, 1]], [[np.nan, 0]]):
            with self.assertRaises(ValueError):
                contact_cycle(law(1), d)
        with self.assertRaises(ValueError):
            contact_cycle(Friction((0, 1), 2, 1, 0, 1), [[0, 0]])

    def test_resolved_equilibrium_can_miss_peak_and_reuse_lower_order_seed(self):
        args = dict(
            nodes=4, orders=[1, 3, 7], frequencies=[1.4], preloads=[0.15], compare_starts=True
        )
        rows = list(study(**args))
        self.assertEqual([r["initial_order"] for r in rows], [None, 1, 3])
        self.assertTrue(all(r["equations_ok"] for r in rows))
        self.assertLess(rows[1]["start_difference"], 1e-9)
        self.assertGreater(rows[1]["normal_peak_delta"], 1e-2)
        self.assertEqual(rows[-1]["port_difference"], 0)
        self.assertGreater(rows[-1]["normal_tail_rms"], 0)
        original = ContactHarmonics.solve

        def fail_warm(solver, w, b, *args, **kwargs):
            if len(b) == 8 and kwargs.get("initial") is not None:
                raise ArithmeticError("missed reference")
            return original(solver, w, b, *args, **kwargs)

        with patch.object(ContactHarmonics, "solve", fail_warm):
            rows = list(study(**args))
        self.assertFalse(rows[-1]["equations_ok"])
        self.assertTrue(rows[-1]["cold_ok"])
        self.assertEqual(rows[-1]["error"], "missed reference")
        self.assertFalse(any("port_difference" in r for r in rows))
