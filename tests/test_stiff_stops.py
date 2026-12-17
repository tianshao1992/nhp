"""Re-evaluate the published 96 rad/s section without repeating three full sweeps."""

import unittest
from pathlib import Path

import numpy as np

from demo.stiff_stops import GAPS, OMEGA, build, mean_force, pulses

SECTION = Path(__file__).parents[1] / "demo/results/reference/stiff_stops/section.csv"


class StiffStopsTests(unittest.TestCase):
    def test_five_distinct_equilibria_on_both_backends(self):
        states = np.loadtxt(SECTION, delimiter=",")
        manual, auto = build(), build("ad")
        self.assertEqual(states.shape, (5, manual.size))
        a = np.linalg.norm(states.reshape(5, -1, 2, 3)[:, 1, :, 0], axis=1)
        self.assertGreater(np.diff(np.sort(a)).min(), 1e-5)
        for state in states:
            q, w = manual.coefficients(state), manual.scalar(OMEGA)
            residual, jac = manual.equilibrium(q, w, True)
            other, ad = auto.equilibrium(q, w, True)
            self.assertLess(max(residual.abs().max(), other.abs().max()).item(), 2e-8)
            self.assertLess(np.linalg.norm(jac - ad) / np.linalg.norm(jac), 1e-7)

    def test_sampled_history_misses_three_nonzero_means(self):
        model = build()
        q = model.coefficients(np.loadtxt(SECTION, delimiter=",")[-1])
        model.aft.process(q)
        self.assertEqual(model.aft.f_time.count_nonzero().item(), 0)
        for i, (grid, values) in enumerate(pulses(q)):
            self.assertEqual(grid[-1] - grid[0], 1)
            self.assertGreater(values.max(), 1000)
            pairs = q.view(-1, 2, 3)[:, :, i]
            mean, width = mean_force(pairs, GAPS[i], model.fn.k)
            self.assertGreater(mean, 0.5)
            self.assertLess(width, 2 * np.pi / 1024)
            self.assertAlmostEqual(mean, model.aft.get_vector()[0, i].item(), delta=1e-7)
