"""何时不应信任一个已收敛的折点 / Independent checks of unresolved sliding."""

import unittest
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec

import numpy as np

from nhp.forces.jenkins import Law
from papers.geometry import MESH
from papers.shroud import Anchor, surface

resolution = import_module("papers.2018_instability_boundary.branch_resolution")


def one_point(axial=-0.1j, compliance=0.0):
    """u_n=cos θ, u_z=Re(a exp(iθ))−G T_z. All other harmonics are prescribed."""
    base = np.zeros((2, 4, 4), complex)
    base[1, :3, -1] = [1, 0, axial]
    base[1, 2, 2] = compliance
    modes = [(np.ones(1), np.zeros((4, 1)))] * 2
    return Anchor(surface(None, np.ones(1), 0), Law(1, 1, 0, 1, samples=4), base, modes, 2.0)


def measure(model):
    return resolution.diagnose(model, model.ref, model.balance(model.ref).solve())


class ResolutionTests(unittest.TestCase):
    def test_zero_displacement_error_does_not_imply_stick(self):
        model = one_point()
        coarse = measure(model)
        self.assertEqual(coarse["residual_um"], 0)
        self.assertEqual(coarse["replay_um"], 0)
        self.assertEqual(coarse["slip_points"], 0)
        self.assertEqual(coarse["flags"], "false_stick")
        self.assertAlmostEqual(coarse["violation_N"], 0.1)
        true = measure(replace(model, law=replace(model.law, method="continuous", samples=16)))
        self.assertEqual(true["slip_points"], 1)
        self.assertEqual(true["flags"], "none")

    def test_same_state_replay_exposes_missing_slip_with_flexible_port(self):
        model = one_point(compliance=0.1)
        coarse = measure(model)
        self.assertLess(coarse["residual_um"], 1e-9)
        self.assertGreater(coarse["work_uJ"], 0)
        self.assertGreater(coarse["replay_um"], 1e-3)
        fine = measure(replace(model, law=replace(model.law, samples=256)))
        self.assertLess(fine["replay_um"], 1e-6)
        self.assertEqual(fine["flags"], "none")

    def test_negative_work_is_recorded_but_not_verified(self):
        model = one_point(axial=0.1 * np.exp(1j * np.pi / 12))
        orbit = model.balance(model.ref).solve()
        row = resolution.check(None, None, model, "root_1", orbit)
        self.assertEqual(row["flags"], "negative_work+false_stick")
        self.assertLess(row["work_uJ"], 0)
        self.assertIsNone(row["jump_um"])

    @unittest.skipUnless(MESH.is_file() and find_spec("skfem"), "cached H8 mesh and scikit-fem")
    def test_h8_middle_root_and_lower_fold_can_miss_all_sliding(self):
        law = Law(0.22, 0.10, 0.31, 0.30)
        rows = resolution.study(settings=[(7, replace(law, samples=n)) for n in (16, 64)])
        by_case = {(r["samples"], r["point"]): r for r in rows}
        self.assertEqual(len(by_case), 10)
        for point in ("root_2", "root_3", "lower"):
            coarse, fine = by_case[16, point], by_case[64, point]
            self.assertLess(coarse["jump_um"], 2e-9)
            self.assertEqual(coarse["slip_points"], 0)
            self.assertEqual(coarse["flags"], "false_stick")
            self.assertEqual(fine["slip_points"], 16)
            self.assertEqual(fine["flags"], "none")
            self.assertLess(abs(coarse["normal_um"] - fine["normal_um"]), 1e-6)
        self.assertLess(by_case[16, "root_2"]["work_uJ"], by_case[64, "root_2"]["work_uJ"] * 0.7)
        self.assertGreater(by_case[16, "lower"]["violation_N"], 0.1)
        self.assertLess(abs(by_case[16, "lower"]["Hz"] - by_case[64, "lower"]["Hz"]), 1e-6)
