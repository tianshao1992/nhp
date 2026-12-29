"""Absolute harmonic coverage for a provisional contact-order stop."""

from math import ceil, tau
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from nhp import HBConfig
from nhp.analysis import AdaptiveContact
from nhp.analysis.contact_order import _timing
from research.sparse_solvers.contact_resonance import problem, reference


class ContactProbeThroughTests(TestCase):
    def test_provisional_stop_misses_a_known_resonant_mode(self):
        omega = 1.0
        frequency = 23.0
        events = reference(frequency, 1e-4)
        solver, b, law = problem(frequency)
        # Angular frequency ratio. Hz/Hz agrees. A 2T basis would use omega/2.
        edge = ceil(frequency / omega)
        self.assertEqual(edge, ceil((frequency / tau) / (omega / tau)))
        self.assertEqual(ceil(frequency / (omega / 2)), 46)

        def solve(through):
            policy = AdaptiveContact(tuple(range(1, 32, 2)), probe=2, probe_through=through)
            out = policy.solve(solver, omega, b, law, HBConfig(1, 96, "analytic"), reuse_state=True)
            self.assertTrue(out.converged)
            last = out.history[-1]
            phase, duration = _timing(events, tuple(zip(last.modes, last.starts, strict=True)))
            return out, phase, duration

        short, wrong, _ = solve(0)
        self.assertEqual(short.history[-1].order, 5)
        self.assertGreater(wrong, 1e-3)
        corrected, phase, duration = solve(edge)
        self.assertEqual(corrected.history[2].probe.order, edge)
        self.assertEqual(corrected.history[2].reason, "probe")
        self.assertGreaterEqual(corrected.history[-1].order, edge)
        self.assertEqual(corrected.history[-1].probe.order, corrected.history[-1].order + 2)
        self.assertLess(phase, 1e-5)
        self.assertLess(duration, 1e-4)
        self.assertLess(corrected.solution.field_residual, 1e-8)

    def test_probe_never_substitutes_for_an_equilibrium(self):
        solver, b, law = problem(23)
        policy = AdaptiveContact((1, 3, 5), probe_through=23)
        run = policy.solve(solver, 1, b, law, HBConfig(1, 48, "analytic"))
        self.assertFalse(run.converged)
        self.assertEqual(run.history[-1].probe.order, 23)
        self.assertEqual(run.solution.displacement.shape, (6, 2))
        self.assertEqual(run.history[-1].matches, 0)

    def test_floor_below_stop_does_not_invoke_predict(self):
        solver, b, law = problem(23.3)
        with patch.object(solver, "predict", side_effect=AssertionError("unused probe")):
            run = AdaptiveContact((1, 3, 5), probe_through=5).solve(
                solver, 1, b, law, HBConfig(1, 48, "analytic")
            )
        self.assertTrue(run.converged)
        self.assertIsNone(run.history[-1].probe)

    def test_probe_error_names_the_actual_order_and_preserves_memory_errors(self):
        solver, b, law = problem(23)
        args = solver, 1, b, law, HBConfig(1, 64, "analytic")
        policy = AdaptiveContact((1, 3, 5), probe=2, probe_through=23)
        with patch.object(solver, "predict", side_effect=np.linalg.LinAlgError("bad mode")):
            run = policy.solve(*args)
        self.assertFalse(run.converged)
        last = run.history[-1].probe
        self.assertEqual((last.order, last.reason, last.error), (23, "failed", "bad mode"))
        with patch.object(solver, "predict", side_effect=MemoryError("cache")):
            with self.assertRaisesRegex(MemoryError, "cache"):
                policy.solve(*args)

    def test_invalid_order_and_nyquist(self):
        for bad in (-1, True, 1.5, np.inf):
            with self.assertRaisesRegex(ValueError, "probe_through"):
                AdaptiveContact((1, 3, 5), probe_through=bad)
        solver, b, law = problem(23)
        ap = AdaptiveContact((1, 3, 5), probe=2, probe_through=np.int64(23))
        with self.assertRaisesRegex(ValueError, "including probe"):
            ap.solve(solver, 1, b, law, HBConfig(1, 46, "analytic"))
        self.assertEqual(solver.factorizations, 0)

    def test_absolute_and_relative_requests_combine_by_maximum(self):
        solver, b, law = problem(23.3)
        policy = AdaptiveContact((1, 3, 5), probe=6, probe_through=9)
        run = policy.solve(solver, 1, b, law, HBConfig(1, 48, "analytic"))
        self.assertTrue(run.converged)
        self.assertEqual(run.history[-1].probe.order, 11)
