"""Frictional orbit turning and the change of sign at a real Floquet multiplier."""

import unittest
from importlib import import_module

import numpy as np

case = import_module("papers.2003_friction_interface.friction_boundary")


class FrictionBoundaryTests(unittest.TestCase):
    def test_amplitude_cut_resolves_both_sides_of_minimum(self):
        seed = [-0.486921, -0.666199, -0.738398, -0.052942, -0.027823, -0.019119]
        rows = []
        for target in (0.1747, 0.175, 0.1753):
            seed, row = case.at_amplitude(seed, np.pi, 1284, target)
            self.assertAlmostEqual(row["normal_um"], target, delta=1e-9)
            self.assertEqual(row["arcs"], 4)
            self.assertLess(row["closure_um"], 1e-9)
            self.assertGreater(row["slip_work_uJ"], 0)
            rows.append(row)
        a, b, c = rows
        self.assertLess(b["kn"], min(a["kn"], c["kn"]) - 0.3)
        self.assertGreater(a["fold_det"], 0)
        self.assertLess(c["fold_det"], 0)
        self.assertLess(a["radius"], 0.85)
        self.assertGreater(c["radius"], 1.09)

    def test_flip_bracket_and_independent_discrete_classification(self):
        seed = [-0.384470, -0.639480, -0.737414, -0.036686, -0.025464, -0.019157]
        for k, stable in [(4600, True), (4700, False)]:
            model = case.Replay(k)
            x, row = case.Events(model).solve(seed, np.pi)
            self.assertEqual(row["flip_det"] > 0, stable)
            self.assertGreater(row["fold_det"], 0.1)
            self.assertEqual(row["radius"] < 1, stable)
            _, discrete = model.solve(x, np.pi, 8192, eps=1e-6)
            self.assertEqual(discrete["switches"], 8)
            self.assertEqual(discrete["radius"] < 1, stable)

    def test_reject_ambiguous_interval_and_check_multiplier(self):
        def sample(det, distance=0.0):
            return None, dict(kn=5 - det, flip_det=det, near_minus=distance, radius=1)

        a, b, c = sample(-1), sample(0), sample(1)
        self.assertEqual(case.crossing([a, b, c], None, "flip"), b)
        for points in [[a, a], [a, c, a], [a, b, b, c]]:
            with self.assertRaisesRegex(ArithmeticError, "bracket"):
                case.crossing(points, None, "flip")
        with self.assertRaisesRegex(ArithmeticError, "critical"):
            case.crossing([a, c], lambda x, k, target: sample(5 - target, 0.1), "flip")
        with self.assertRaises(ValueError):
            case.at_amplitude(np.zeros(6), 0.0, 1284, 0.0)
