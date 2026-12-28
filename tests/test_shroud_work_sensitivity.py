"""双切向耗能 / Derivative of the force and of the orbit both enter the work."""

import unittest
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec

import numpy as np

from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import JenkinsBalance
from nhp.harmonic.jenkins import Orbit, pairs, phasors
from papers.geometry import MESH

work = import_module("papers.2018_instability_boundary.work_sensitivity")


class WorkSensitivityTests(unittest.TestCase):
    def test_antisymmetric_weight_ignores_normal_and_dc(self):
        rng = np.random.default_rng(42)
        q, f = rng.normal(size=(2, 5, 3, 9))
        z, force = phasors(q), phasors(f)
        orbit = Orbit(z, force, None, None, None, 0)
        v = work.work_weight(z)
        np.testing.assert_array_equal(v[:, 0], 0)
        np.testing.assert_array_equal(v[:, :, 0], 0)
        self.assertAlmostEqual(np.vdot(f, v), orbit.work.sum())
        self.assertAlmostEqual(np.vdot(q, work.work_weight(force)), -orbit.work.sum())

    def test_work_gradient_includes_state_dependent_reaction(self):
        law = Law(1.0, 0.4, 0.05, 0.4, samples=128)
        z = np.array([[0, 0, 0], [1.0, 0.1 + 0.2j, -0.4j]])
        q = pairs(z)

        def model(trial):
            return JenkinsBalance(np.zeros((2, 3, 3)), z, [1.0], trial)

        bal = model(law)
        lin = bal.linearize(q)
        fixed, grad = work.work_gradient(lin)
        direction = np.random.default_rng(7).normal(size=q.shape)
        dq = 1e-6 * direction
        central = (bal.orbit(q + dq).work.sum() - bal.orbit(q - dq).work.sum()) / 2e-6
        self.assertAlmostEqual(np.vdot(grad, direction), central, places=7)
        frozen = -work.work_weight(lin.reaction)
        self.assertGreater(abs(np.vdot(frozen, direction) - central), 1e-3)
        for key in ("preload", "mu"):
            values = [
                model(replace(law, **{key: getattr(law, key) + dp})).orbit(q).work.sum()
                for dp in (-1e-6, 1e-6)
            ]
            self.assertAlmostEqual(fixed[key], (values[1] - values[0]) / 2e-6, places=7)

    @unittest.skipUnless(MESH.is_file() and find_spec("skfem"), "cached H8 mesh and scikit-fem")
    def test_h8_false_stick_makes_both_discrete_mu_derivatives_vanish(self):
        rows = work.study(samples=(16, 64))
        by_case = {(r["samples"], r["parameter"]): r for r in rows}
        coarse, fine = by_case[16, "mu"], by_case[64, "mu"]
        self.assertEqual(coarse["flags"], "false_stick")
        self.assertLess(abs(coarse["total"]), 1e-10)
        self.assertLess(abs(coarse["central"]), 1e-8)
        self.assertEqual(fine["flags"], "none")
        self.assertAlmostEqual(fine["total"], 0.015103, places=5)
        pressure = by_case[64, "preload"]
        self.assertLess(pressure["fixed"], 0.0)
        self.assertGreater(pressure["total"], 0.3)
        for row in rows:
            self.assertAlmostEqual(row["fixed"], row["fixed_central"], places=7)
            self.assertAlmostEqual(row["total"], row["central"], places=7)
            self.assertLess(row["max_jump_um"], 2e-9)
            self.assertLess(row["max_field_N"], 1e-6)
