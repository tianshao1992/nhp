"""EO4 two-mode stability checks on prescribed H8 reduction coefficients."""

import unittest
from math import pi

import numpy as np

from examples.shroud.stability import (
    KN,
    KT,
    MU,
    Cycle,
    _direct,
    at_preload,
    folds,
    orbit,
    record,
    sensitivity,
    verify,
)


class ShroudStabilityTests(unittest.TestCase):
    def test_contact_limits_closure_and_independent_perturbations(self):
        o = at_preload(2800, 0.05, 0.1, 3.1)
        c = Cycle(o, 512).solve()
        self.assertLess(c.closure, 1e-10)
        self.assertLess(o.normal_error, 1e-10)
        # Both unilateral contacts lose their history during separation.
        y = np.r_[c.y[:-1], -c.y[:-1]]
        x = c.history[:, 0]
        limits = MU * np.maximum(o.p + KN * y[:, None] * [1, -1], 0)
        tractions = c.history[:, 2:]
        trial = np.roll(tractions, 1, axis=0) + KT * (x - np.roll(x, 1))[:, None]
        np.testing.assert_allclose(tractions, np.clip(trial, -limits, limits), atol=1e-11)
        for limit, trial_force in zip(limits.T, trial.T):
            self.assertTrue(np.any(limit == 0))
            self.assertTrue(np.any((limit > 0) & (np.abs(trial_force) > limit)))
            self.assertTrue(np.any(np.abs(trial_force) < limit))
        errors = verify(c)
        self.assertLess(errors["direct_normal_closure"], 1e-9)
        self.assertLess(errors["normal_map_error"], 2e-5)
        self.assertLess(errors["tangent_map_error"], 2e-6)

    def test_three_solutions_and_growth_of_unstable_perturbation(self):
        a, b = folds(3240)
        angles = [0.1, a.d, b.d, 3.1]
        cases = [
            Cycle(at_preload(3240, 0.31, left, right), 256).solve()
            for left, right in zip(angles, angles[1:])
        ]
        self.assertEqual([max(abs(c.multipliers)) > 1 for c in cases], [False, True, False])
        self.assertTrue(all(c.multipliers.shape == (6,) for c in cases))
        self.assertTrue(all(max(abs(c.multipliers[2:])) < 0.95 for c in cases))
        np.testing.assert_allclose(
            [record(c)["y1_um"] for c in cases], [1.56637, 3.20294, 19.50325], rtol=1e-5
        )
        o = cases[1].orbit
        roots, vectors = np.linalg.eig(o.normal_map)
        v = vectors[:, np.argmax(abs(roots))]
        x = np.array([o.p / KN, o.velocity])
        h = 1e-4
        gain = v @ (_direct(o, x + h * v) - _direct(o, x - h * v)) / (2 * h)
        self.assertGreater(gain, 1.06)
        self.assertAlmostEqual(gain, max(roots), delta=2e-5)

    def test_preload_sensitivity_tracks_the_same_solution(self):
        a, b = folds(3240)
        for p in (0.30, 0.31, 0.45):

            def branch(w):
                return Cycle(at_preload(3240, w, a.d, b.d), 256).solve()

            h = 1e-6
            exact = sensitivity(branch(p))
            fd = (max(abs(branch(p + h).multipliers)) - max(abs(branch(p - h).multipliers))) / (
                2 * h
            )
            self.assertAlmostEqual(exact, fd, delta=2e-6)
        self.assertEqual(sensitivity(Cycle(orbit(3240, 0.8), 256).solve()), 0.0)

    def test_fold_has_unit_multiplier_and_stationary_preload(self):
        self.assertFalse(folds(3210))
        for f in (3215, 3240, 3340, 3410):
            low, high = folds(f)
            self.assertLess(low.p, high.p)
            for o in (low, high):
                c = Cycle(o, 256).solve()
                self.assertLess(abs(o.dp_dd), 1e-8)
                self.assertLess(min(abs(c.multipliers - 1)), 1e-9)
                self.assertLess(max(abs(c.multipliers[2:])), 1)
                with self.assertRaisesRegex(ValueError, "singular"):
                    sensitivity(c)

    def test_temporal_refinement(self):
        o = at_preload(3240, 0.31, 1.5, 2.5)
        coarse, medium, fine = [record(Cycle(o, n).solve()) for n in (128, 1024, 4096)]
        for key in ("rho_tangent", "x1_um"):
            self.assertLess(abs(fine[key] - medium[key]), 1e-4)
            self.assertLess(abs(fine[key] - medium[key]), abs(fine[key] - coarse[key]))

    def test_invalid_parameters(self):
        for f, d in ((0, 1), (2800, 0), (2800, pi)):
            with self.assertRaises(ValueError):
                orbit(f, d)
        with self.assertRaises(ValueError):
            Cycle(orbit(3240, 1.0), 2)
