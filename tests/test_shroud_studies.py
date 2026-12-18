"""Joint-level energy, peak optimization and independent response checks."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from examples.shroud.model import problem
from examples.shroud.response import amplitude, contact, peak_derivative, solve
from research.shroud.mesh import INPUTS, OUT

MESH = OUT / Path(INPUTS[8][0]).name


@unittest.skipUnless(MESH.is_file() and find_spec("skfem"), "cached H8 mesh and scikit-fem")
class ShroudStudyTests(unittest.TestCase):
    def test_port_rank_and_blade_observable(self):
        with self.assertRaisesRegex(ValueError, "rank-deficient"):
            solve(problem(count=1, corrected=False), 2800)
        hb = problem(eo=1)
        with self.assertRaisesRegex(ValueError, "EO4"):
            peak_derivative(hb, 2800, solve(hb, 2800), "mu")

    def test_direct_preload_sweep_preserves_state(self):
        branch = import_module("examples.2004_direct_parameters.shroud").branch
        rows = branch(2800, 0.5)
        self.assertAlmostEqual(rows[0]["open"], 1)
        for row in (rows[len(rows) // 2], rows[-2], rows[-1]):
            hb = problem(row["p_N"])
            q = solve(hb, 2800)
            self.assertAlmostEqual(row["axial_um"], amplitude(q) / 2, places=7)
            for key, value in contact(hb, q).items():
                self.assertAlmostEqual(row[key], value, places=7)

    def test_friction_loss_and_energy_balance(self):
        energy = import_module("examples.2011_flutter_energy.shroud").energy
        for mu in (0, 0.3, 5):
            hb = problem(2.276475, mu=mu, h=5, count=48)
            q = solve(hb, 2800)
            work = energy(hb, 2800, q)
            self.assertLess(work["relative_defect"], 1e-5)
            if mu == 0.3:
                self.assertGreater(work["friction_uJ"], 1)
            else:
                self.assertAlmostEqual(work["friction_uJ"], 0, places=7)

    def test_local_preload_minimum(self):
        minimum = import_module("examples.2011_multiparametric_peaks.shroud").minimum
        seed = 2780, solve(problem(2.3), 2780)
        row = minimum(0.3, (2.1, 2.45), seed)
        np.testing.assert_allclose(
            [row["p_N"], row["Hz"], row["axial_um"]],
            [2.276475, 2779.59178, 6.783715],
            rtol=2e-6,
        )
        self.assertLess(abs(row["dA_dp"]), 1e-6)
