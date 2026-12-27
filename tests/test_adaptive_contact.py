"""Check order selection at constant, rotating and nearly invisible contact windows."""

import unittest
from dataclasses import astuple
from math import tau
from types import SimpleNamespace

import numpy as np

from nhp import HBConfig
from nhp.analysis import AdaptiveContact, contact_cycle
from nhp.analysis.contact_order import _timing
from nhp.fem import ContactHarmonics
from nhp.forces import Friction
from research.sparse_solvers.contact_harmonics import chain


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
