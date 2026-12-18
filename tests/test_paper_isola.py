"""Wang §4.1, p. 613. Check the printed intervals without precomputed files."""

import unittest
from importlib import import_module
from math import tau

import numpy as np

from nhp import CubicSearch

paper = import_module("papers.2022_cubic_isola.run")


class PaperIsolaTests(unittest.TestCase):
    def test_printed_intervals(self):
        finder = CubicSearch(paper.build())
        folds = finder.folds(np.linspace(10, 100, 181) * tau) / tau
        rows = [
            dict(H=1, branch=name, Hz=hz)
            for name, hz in zip(("isola", "isola", "main", "main"), folds, strict=True)
        ]
        comparison = paper.compare_folds(rows[::-1])
        self.assertEqual([r["paper_Hz"] for r in comparison], [63.49, 73.88, 77.90, 82.25])
        self.assertLess(max(abs(r["difference_Hz"]) for r in comparison), 0.01)
        with self.assertRaises(ValueError):
            paper.compare_folds(rows[:-1])

    def test_table_2_solution_counts(self):
        for order in range(1, 5):
            with self.subTest(order=order):
                finder = CubicSearch(paper.build(order))
                self.assertEqual(len(finder.roots(70 * tau)), 3)
