"""Check order selection at constant, rotating and nearly invisible contact windows."""

import unittest
from dataclasses import astuple
from math import tau
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.optimize import root

from nhp import HBConfig
from nhp.analysis import AdaptiveContact, contact_cycle
from nhp.analysis.contact_order import _timing
from nhp.fem import ContactHarmonics
from nhp.forces import Friction
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_resonance import compare, problem, reference


def law(preload):
    return Friction((0, 1), 2, 1, preload, 0.5, integration="event")


def response(h, *, mode=1, angle=0.0):
    d = np.zeros((h + 1, 2), complex)
    d[0, 0] = 1.0
    d[mode, 1] = 1e-6 * np.exp(1j * angle)
    return d


class Sequence:
    """Isolate the stopping rule. The synthetic spectra are not equilibria."""

    def __init__(self, *states):
        self.states = iter(states)

    def solve(self, omega, b, force, config, *, initial):
        return SimpleNamespace(displacement=next(self.states))


class ContactOrderTests(unittest.TestCase):
    def test_only_a_whole_drive_period_can_be_removed_from_a_double_orbit(self):
        a = response(3)
        a[2, 1], a[3, 1] = 2e-6, 0.4e-6j
        b = np.pad(a, ((0, 2), (0, 0)))
        b[1::2] *= -1
        saved = a.copy()
        policy = AdaptiveContact((3, 5), confirmations=1, odd_rtol=0.01)
        args = 1, [[0], [0], [1]], law(0), HBConfig()
        run = policy.solve(Sequence(a, b), *args)
        self.assertTrue(run.converged)
        self.assertEqual(run.history[-1].odd_change, 0)
        self.assertLess(run.history[-1].phase, 1e-10)
        np.testing.assert_array_equal(a, saved)
        b[3] *= -1
        self.assertFalse(policy.solve(Sequence(a, b), *args).converged)
        with self.assertRaisesRegex(ValueError, "even forcing"):
            policy.solve(Sequence(), 1, [[0], [1]], law(0), HBConfig())
        for kw in [dict(odd_atol=1), dict(odd_rtol=-1), dict(odd_rtol=np.nan)]:
            with self.assertRaises(ValueError):
                AdaptiveContact((3, 5), **kw)

    def test_even_coefficient_error_can_exceed_the_weak_odd_signal(self):
        a = response(3)
        a[2, 1] = 1.0
        b = np.pad(a, ((0, 2), (0, 0)))
        b[4, 1] = 2e-8
        args = 1, [[0], [0], [1]], law(-2), HBConfig()
        plain = AdaptiveContact((3, 5), confirmations=1)
        self.assertTrue(plain.solve(Sequence(a, b), *args).converged)
        policy = AdaptiveContact((3, 5), confirmations=1, odd_rtol=0.01, odd_atol=1e-7)
        result = policy.solve(Sequence(a, b), *args)
        self.assertFalse(result.converged)
        self.assertEqual(result.history[-1].reason, "odd")
        self.assertAlmostEqual(result.history[-1].odd_change, 0.02)
        for x, y in [(0, 0), (1e-7, 1.001e-7), (1.001e-7, 1e-7)]:
            a[1, 1], b[1, 1] = x, y
            result = policy.solve(Sequence(a, b), *args)
            self.assertFalse(result.converged)
            self.assertIsNone(result.history[-1].odd_change)

    def test_exact_order_predictor_cannot_replace_cross_order_comparison(self):
        a, b = response(3), response(5)
        a[2, 1] = b[2, 1] = 1.0
        b[1, 1] *= 1.1
        calls = []

        def prediction(h):
            calls.append(h)
            return b

        policy = AdaptiveContact((3, 5), confirmations=1, odd_rtol=0.01)
        run = policy.solve(Sequence(a, b), 1, [[0]], law(-2), HBConfig(), predict_order=prediction)
        self.assertEqual(calls, [5])
        self.assertFalse(run.converged)
        self.assertAlmostEqual(run.history[-1].odd_change, 1 / 11)

    def test_probe_also_rejects_a_change_above_the_odd_scale(self):
        class WeakProbe(Sequence):
            def predict(self, *args, **kwargs):
                d = response(7)
                d[2, 1], d[6, 1] = 1.0, 3e-8
                return SimpleNamespace(
                    initial_error=1,
                    newton_error=0.1,
                    refined_error=1e-12,
                    refined=d,
                    tangent_error=None,
                )

        a = response(3)
        a[2, 1] = 1.0
        b = np.pad(a, ((0, 2), (0, 0)))
        policy = AdaptiveContact((3, 5), confirmations=1, odd_rtol=0.01, probe=2)
        run = policy.solve(WeakProbe(a, b), 1, [[0]], law(-2), HBConfig())
        self.assertFalse(run.converged)
        self.assertEqual(run.history[-1].probe.reason, "odd")
        self.assertAlmostEqual(run.history[-1].probe.odd_change, 0.03)

    def test_stationary_margin_exposes_a_touch_missing_in_both_orders(self):
        # N*(π) = (c-1) ε. The main pulse and its two edges hardly change.
        eps = 1e-6

        def series(h, c, angle):
            a = np.zeros((h + 1, 2), complex)
            a[:3, 1] = [-0.5 - eps, 0.5, 1]
            a[h, 1] += c * eps
            return np.exp(1j * angle * np.arange(h + 1)[:, None]) * a

        for angle in (0, np.pi, 1.1):
            a, b, c = (series(h, q, angle) for h, q in [(2, 0), (4, 0.8), (6, 1.2)])
            plain = AdaptiveContact((2, 4, 6), confirmations=1)
            checked = AdaptiveContact((2, 4, 6), confirmations=1, margin_factor=1)
            args = 1, [[0]], law(0), HBConfig()
            first = plain.solve(Sequence(a, b), *args)
            second = checked.solve(Sequence(a, b, c), *args)
            self.assertTrue(first.converged)
            self.assertFalse(second.converged)
            self.assertEqual(second.history[1].reason, "margin")
            self.assertAlmostEqual(second.history[1].cycle.normal_margin, 0.2 * eps, delta=2e-15)
            self.assertEqual(second.history[2].modes.count("open"), 2)
            self.assertTrue(checked.solve(Sequence(a, series(4, 0.1, angle)), *args).converged)

    def test_constant_clearance_and_exact_grazing(self):
        for p in (-2, 0, 1.5):
            self.assertEqual(contact_cycle(law(p), [[0, 0]]).normal_margin, abs(p))
        a = np.zeros((2, 2))
        b = np.zeros((4, 2))
        policy = AdaptiveContact((1, 3), confirmations=1, margin_factor=1)
        self.assertFalse(policy.solve(Sequence(a, b), 1, [[0]], law(0), HBConfig()).converged)
        for f in (-1, True, np.nan, np.inf):
            with self.assertRaises(ValueError):
                AdaptiveContact((1, 3), margin_factor=f)

    def test_detuned_affine_reference_near_the_seventeenth_harmonic(self):
        events = reference(16.9999, 1e-5, panels=4096)
        self.assertEqual([m for m, _ in events], ["elastic", "positive", "open"])
        np.testing.assert_allclose(
            [t for _, t in events], [5.2140923, 6.76554981, 7.28494153], rtol=0, atol=5e-7
        )
        coarse, fine = compare(16.9999, 1e-5, [0, 16])
        self.assertGreater(coarse["duration"], 0.15)
        self.assertLess(fine["duration"], 1e-5)
        self.assertTrue(fine["passed"])

    def test_affine_reference_eliminates_initial_state_after_stagnation(self):
        sizes = []

        def stall_once(fun, guess, **options):
            sizes.append(len(guess))
            if len(sizes) == 1:
                return SimpleNamespace(x=guess)
            return root(fun, guess, **options)

        with patch("research.sparse_solvers.contact_resonance.root", stall_once):
            events = reference(16.9999, 1e-5)
        self.assertEqual(sizes, [7, 3, 7])
        np.testing.assert_allclose(
            [t for _, t in events], [5.2140923, 6.76554981, 7.28494153], rtol=0, atol=5e-7
        )

    def test_omitted_resonant_harmonic_vetoes_an_apparent_stop(self):
        base, probed = compare(7, 1e-4, [0, 2])
        self.assertTrue(base["converged"])
        self.assertFalse(base["passed"])
        self.assertEqual(base["order"], 5)
        self.assertGreater(base["duration"], 0.04)
        self.assertLess(base["field"], 1e-12)
        self.assertTrue(probed["passed"])
        self.assertEqual(probed["order"], 11)
        self.assertLess(probed["duration"], 1e-5)
        self.assertEqual(probed["probes"], 2)

    def test_newton_krylov_probe_vetoes_the_same_false_stop(self):
        solver, b, force = problem()
        policy = AdaptiveContact(tuple(range(1, 16, 2)), probe=2)
        args = solver, 1.0, b, force, HBConfig(1, 192, "analytic")
        full = policy.solve(*args, max_err=1e-12)
        action = policy.solve(*args, max_err=1e-12, krylov_order=0)
        self.assertTrue(action.converged)
        self.assertEqual([s.reason for s in action.history], [s.reason for s in full.history])
        np.testing.assert_allclose(action.solution.x, full.solution.x, rtol=0, atol=1e-11)

    def test_probe_does_not_claim_a_root_or_guarantee_a_wider_band(self):
        solver, b, force = problem()
        policy = AdaptiveContact((1, 3, 5), probe=2)
        run = policy.solve(solver, 1.0, b, force, HBConfig(1, 128, "analytic"))
        self.assertFalse(run.converged)
        last = run.history[-1]
        self.assertEqual((last.reason, last.matches, last.probe.order), ("probe", 0, 7))
        self.assertIn("duration", last.probe.reason)
        self.assertLess(last.probe.refined_error, last.probe.initial_error)
        self.assertEqual(len(run.solution.displacement), 6)
        short, wide = compare(9, 1e-4, [2, 8])
        self.assertTrue(short["converged"])
        self.assertFalse(short["passed"])
        self.assertTrue(wide["passed"])
        with self.assertRaisesRegex(ValueError, "including probe"):
            policy.solve(solver, 1.0, b, force, HBConfig(1, 14))

    def test_unreliable_predictor_prevents_acceptance(self):
        class BadProbe(Sequence):
            def predict(self, *args, **kwargs):
                return SimpleNamespace(
                    initial_error=1.0,
                    newton_error=0.01,
                    refined_error=0.8,
                    refined=response(7),
                    tangent_error=None,
                )

        run = AdaptiveContact((1, 3, 5), probe=2).solve(
            BadProbe(response(1), response(3), response(5)), 1, [[0]], law(0), HBConfig()
        )
        self.assertFalse(run.converged)
        self.assertEqual(run.history[-1].probe.reason, "residual")
        self.assertEqual(run.history[-1].probe.newton_error, 0.01)
        for p in (-1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "probe"):
                AdaptiveContact((1, 3), probe=p)

    def test_singular_probe_keeps_the_equilibrium_and_does_not_hide_memory_errors(self):
        class FailedProbe(Sequence):
            def predict(self, *args, **kwargs):
                raise failure

        def attempt():
            return AdaptiveContact((1, 3, 5), probe=2).solve(
                FailedProbe(response(1), response(3), response(5)),
                1,
                [[0]],
                law(0),
                HBConfig(),
                on_step=steps.append,
            )

        steps = []
        failure = np.linalg.LinAlgError("singular H7")
        run = attempt()
        self.assertFalse(run.converged)
        self.assertEqual([s.order for s in steps], [1, 3, 5])
        self.assertEqual(steps[-1].matches, 0)
        self.assertEqual(steps[-1].probe.order, 7)
        self.assertEqual(steps[-1].probe.error, "singular H7")
        failure = MemoryError("budget")
        with self.assertRaisesRegex(MemoryError, "budget"):
            attempt()

    def test_small_coefficient_change_can_hide_three_impacts_instead_of_one(self):
        a, b = response(1), response(3, mode=3)
        force = law(0)
        np.testing.assert_allclose(
            astuple(contact_cycle(force, a)), astuple(contact_cycle(force, b)), atol=1e-15
        )
        result = AdaptiveContact((1, 3), confirmations=1).solve(
            Sequence(a, b), 1, [[0]], force, HBConfig()
        )
        last = result.history[-1]
        self.assertLess(last.coefficients, 1e-4)
        self.assertEqual(last.modes.count("open"), 3)
        self.assertIn("sequence", last.reason)

    def test_balance_rejection_stops_before_a_probe_or_a_new_seed(self):
        steps = []
        solver = Sequence(response(1), response(3), response(5))
        result = AdaptiveContact((1, 3, 5, 7), probe=2).solve(
            solver,
            1,
            [[0]],
            law(0),
            HBConfig(),
            verify=lambda out, cycle: len(out.displacement) < 6,
            on_step=steps.append,
        )
        self.assertFalse(result.converged)
        self.assertEqual([s.order for s in steps], [1, 3, 5])
        self.assertEqual(steps[-1].reason, "verification")
        self.assertEqual(steps[-1].matches, 0)
        self.assertIsNone(steps[-1].probe)
        np.testing.assert_array_equal(result.solution.displacement, response(5))
        self.assertFalse(result.converged)

    def test_forced_phase_is_not_arbitrary_and_a_mismatch_resets_confirmations(self):
        states = [response(h, angle=0.02 if h >= 5 else 0.0) for h in (1, 3, 5, 7)]
        result = AdaptiveContact((1, 3, 5, 7)).solve(
            Sequence(*states), 1, [[0]], law(0), HBConfig()
        )
        self.assertEqual([s.matches for s in result.history], [0, 1, 0, 1])
        self.assertIn("phase", result.history[2].reason)
        self.assertAlmostEqual(result.history[2].phase, 0.02)
        for step in result.history:
            self.assertEqual(len(step.modes), len(step.starts))
            self.assertTrue(all(0 <= t < tau for t in step.starts))
        self.assertFalse(result.converged)

    def test_large_dc_must_not_hide_a_reversed_dynamic_axis(self):
        a, b = response(1), response(3, angle=np.pi)
        result = AdaptiveContact((1, 3), confirmations=1).solve(
            Sequence(a, b), 1, [[0]], law(2), HBConfig()
        )
        last = result.history[-1]
        self.assertLess(last.coefficients, 1e-4)
        self.assertAlmostEqual(last.dynamic, 2.0)
        self.assertEqual(last.reason, "dynamic")
        self.assertFalse(result.converged)
        relaxed = AdaptiveContact((1, 3), displacement_atol=3e-6, confirmations=1).solve(
            Sequence(a, b), 1, [[0]], law(2), HBConfig()
        )
        self.assertTrue(relaxed.converged)

    def test_cut_inside_the_gap_does_not_introduce_an_extra_event(self):
        result = AdaptiveContact((1, 3), confirmations=1).solve(
            Sequence(response(1), response(3)),
            1,
            [[0]],
            law(0),
            HBConfig(),
            expected_modes=("open", "elastic", "open"),
        )
        self.assertTrue(result.converged)

    def test_wrapping_signs_and_short_intervals(self):
        before = (("open", 0.5), ("elastic", 2), ("negative", tau - 1e-5))
        after = (("negative", 1e-5), ("open", 0.50002), ("elastic", 2.00002))
        phase, duration = _timing(before, after)
        self.assertAlmostEqual(phase, 2e-5)
        self.assertAlmostEqual(duration, 0)
        reversed_slip = (("positive", 1e-5), *after[1:])
        self.assertTrue(np.isinf(_timing(before, reversed_slip)[0]))
        pulse = (("open", 0), ("elastic", 1), ("positive", 1.00001))
        longer = (("open", 0), ("elastic", 1), ("positive", 1.00002))
        self.assertAlmostEqual(_timing(pulse, longer)[1], 0.5)
        self.assertEqual(_timing((("open", 0),), (("open", 4),)), (0.0, 0.0))

    def test_expected_sequence_rejects_consistent_missing_contact(self):
        result = AdaptiveContact((1, 3, 5)).solve(
            Sequence(*(response(h) for h in (1, 3, 5))),
            1,
            [[0]],
            law(0),
            HBConfig(),
            expected_modes=("open", "elastic", "negative"),
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.history[-1].reason, "unexpected sequence")

    def test_sparse_chain_both_backends_stop_and_reuse_linear_responses(self):
        b = np.array([[0, 0], [1, -1j]])
        for backend in ("analytic", "ad"):
            solver = ContactHarmonics(*chain(4))
            result = AdaptiveContact((1, 3, 5, 7)).solve(
                solver,
                1.4,
                b,
                law(-5),
                HBConfig(1, 64, backend),
                reuse_state=True,
                expected_modes=("open",),
            )
            self.assertTrue(result.converged)
            self.assertEqual(result.history[-1].order, 5)
            self.assertEqual(solver.factorizations, 6)
            self.assertEqual(result.solution.displacement.shape, (6, 2))
            self.assertLess(result.solution.residual, 1e-10)

    def test_coupled_recontact_with_slip_from_order_three(self):
        force = Friction((0, 1), 2.0, 10.0, 0.15, 0.3, integration="event")
        policy = AdaptiveContact((3, 5, 9, 13, 17, 21, 25, 31, 39))
        results = []
        for backend in ("analytic", "ad"):
            result = policy.solve(
                ContactHarmonics(*chain(4)),
                1.4,
                [[0, 0], [1, -1j]],
                force,
                HBConfig(3, 256, backend),
                reuse_state=True,
                polish=True,
            )
            last = result.history[-1]
            self.assertTrue(result.converged)
            self.assertEqual(last.matches, 2)
            self.assertCountEqual(last.modes, ("open", "elastic", "negative"))
            self.assertAlmostEqual(last.cycle.sliding_fraction, 0.489, delta=0.001)
            self.assertLess(result.solution.residual, 1e-10)
            results.append(result)
        a, b = results
        np.testing.assert_allclose(
            a.solution.displacement, b.solution.displacement, atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(a.history[-1].starts, b.history[-1].starts, atol=1e-9, rtol=0)

    def test_progress_keeps_completed_steps_and_propagates_later_failures(self):
        class FailingSequence(Sequence):
            def solve(self, omega, b, force, config, *, initial):
                if config.harmonics == 5:
                    raise ArithmeticError("lost equilibrium")
                return super().solve(omega, b, force, config, initial=initial)

        steps = []
        with self.assertRaisesRegex(ArithmeticError, "lost equilibrium"):
            AdaptiveContact((1, 3, 5)).solve(
                FailingSequence(response(1), response(3)),
                1.0,
                [[0]],
                law(0),
                HBConfig(),
                on_step=steps.append,
            )
        self.assertEqual([(s.order, s.matches) for s in steps], [(1, 0), (3, 1)])

    def test_skipping_a_failed_equilibrium_restarts_the_confirmation_count(self):
        class Interrupted(Sequence):
            def solve(self, omega, b, force, config, *, initial):
                if config.harmonics == 5:
                    initial[:] = np.nan  # A failed solver may overwrite its working array.
                    raise ArithmeticError("stalled")
                if config.harmonics == 7:
                    np.testing.assert_array_equal(initial, response(7))
                return super().solve(omega, b, force, config, initial=initial)

        policy = AdaptiveContact((1, 3, 5, 7, 9, 11), max_skips=1)
        solver = Interrupted(*(response(h) for h in (1, 3, 7, 9, 11)))
        log = []
        run = policy.solve(
            solver, 1, [[0]], law(0), HBConfig(), on_skip=lambda h, err: log.append((h, err))
        )
        self.assertTrue(run.converged)
        self.assertEqual([s.matches for s in run.history], [0, 1, 0, 1, 2])
        self.assertEqual(run.history[2].reason, "restart")
        self.assertEqual(run.skipped, ((5, "stalled"),))
        self.assertEqual(tuple(log), run.skipped)

    def test_no_restart_without_a_seed_budget_or_valid_physics(self):
        class FailAt(Sequence):
            def solve(self, omega, b, force, config, *, initial):
                if config.harmonics in failed:
                    raise ArithmeticError(f"failed H{config.harmonics}")
                return SimpleNamespace(displacement=response(config.harmonics))

        for failed, expected in [({1}, 1), ({3, 5}, 5), ({7}, 7)]:
            with self.assertRaisesRegex(ArithmeticError, f"failed H{expected}"):
                AdaptiveContact((1, 3, 5, 7, 9, 11, 13), max_skips=1, confirmations=3).solve(
                    FailAt(), 1, [[0]], law(0), HBConfig()
                )
        rejected = AdaptiveContact((1, 3, 5, 7, 9), max_skips=1).solve(
            Sequence(response(1), response(3)),
            1,
            [[0]],
            law(0),
            HBConfig(),
            verify=lambda out, cycle: len(out.displacement) < 4,
        )
        self.assertFalse(rejected.converged)
        self.assertEqual(rejected.history[-1].reason, "verification")
        self.assertEqual(rejected.skipped, ())
        for value in (-1, 0.1, True):
            with self.assertRaises(ValueError):
                AdaptiveContact((1, 3), max_skips=value)

    def test_never_silently_drop_forcing_or_use_an_unsupported_contact(self):
        policy = AdaptiveContact((1, 3))
        b = np.array([[0, 0], [0, 0], [0, 1]])
        with self.assertRaisesRegex(ValueError, "applied harmonics"):
            policy.solve(None, 1.0, b, law(0), HBConfig())
        with self.assertRaisesRegex(ValueError, "Samples"):
            policy.solve(None, 1.0, b[:2], law(0), HBConfig(1, 6))
        with self.assertRaisesRegex(ValueError, "event"):
            policy.solve(None, 1.0, b[:2], Friction((0, 1), 2, 1, 0, 0.5), HBConfig())
        for orders in [(1,), (1, 2), (2, 1), (3, 3), (True, 3)]:
            with self.assertRaises(ValueError):
                AdaptiveContact(orders)
        for options in (dict(phase_atol=np.nan), dict(loss_atol=-1), dict(confirmations=0)):
            with self.assertRaises(ValueError):
                AdaptiveContact((1, 3), **options)
