"""Coverage of the finite design space, tied extrema and cyclic symmetry."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from itertools import product

import numpy as np

from research.shroud.mesh import OUT

case = import_module("examples.2001_worst_mistuning.shroud")


class WorstPreloadTests(unittest.TestCase):
    def test_classes_cover_each_balanced_assignment_once(self):
        expected = {"".join(p) for p in product("HL", repeat=8) if p.count("H") == 4}
        seen = set()
        representatives = list(case.patterns())
        self.assertEqual(len(representatives), 10)
        for code, count in representatives:
            orbit = {code[i:] + code[:i] for i in range(8)}
            self.assertTrue(seen.isdisjoint(orbit))
            self.assertEqual(len(orbit), count)
            seen.update(orbit)
        self.assertEqual(seen, expected)
        self.assertEqual(len(seen), 70)

    def test_ties_keep_all_controlling_blades(self):
        self.assertEqual(case.leaders(np.array([1.0, 1.1, 1.1 - 1e-12, 1.09])), "2 3")
        self.assertEqual(case.leaders(np.ones(8)), "1 2 3 4 5 6 7 8")

    @unittest.skipUnless(
        find_spec("skfem") and (OUT / "simple_blade_disc.inp").is_file(),
        "requires scikit-fem and the cached NDCSI4 mesh",
    )
    def test_worst_class_and_shifted_phases(self):
        rows, blades = case.evaluate(2700, case.kernels(2700))
        self.assertEqual((len(rows), len(blades)), (10, 80))
        self.assertLess(max(r["rotation_error_um"] for r in rows), 1e-8)
        worst = max(rows, key=lambda row: row["direct_ratio"])
        prediction = max(rows, key=lambda row: row["linear_ratio"])
        self.assertEqual(worst["pattern"], "HHLLHHLL")
        self.assertEqual(worst["direct_blades"], "4 8")
        self.assertEqual(prediction["pattern"], worst["pattern"])
        self.assertEqual(prediction["linear_blades"], worst["direct_blades"])
        self.assertAlmostEqual(worst["direct_ratio"], 1.06039077, places=6)
        self.assertAlmostEqual(prediction["linear_ratio"], 1.06006177, places=6)
