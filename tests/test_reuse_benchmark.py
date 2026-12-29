"""Check paired coverage, order, aggregation and rejection of false speedups."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from research.sparse_solvers import reuse_benchmark as bench


class ReuseBenchmarkTests(unittest.TestCase):
    def test_all_cases_and_partial_blocks(self):
        report = bench.benchmark(2, layer_side=4, layers=19, shift_side=5, shifts=11)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["passed"])
        self.assertEqual(
            [c["name"] for c in report["cases"]],
            ["independent", "uniform", "general", "shifted"],
        )
        self.assertEqual(report["cases"][0]["n"], 19 * 16)
        self.assertEqual(report["cases"][-1]["block"], 8)
        for case in report["cases"]:
            self.assertFalse(case["errors"])
            self.assertEqual(len(case["trials"]), 3)
            for i, row in enumerate(case["trials"]):
                self.assertEqual(row["warmup"], i == 0)
                self.assertEqual(row["order"][0], "reuse" if i % 2 else "baseline")
                self.assertLessEqual(row["max_relative_difference"], case["agreement"])
                for key in row["order"]:
                    self.assertLessEqual(row[key]["max_relative_residual"], case["rtol"])

    def test_warmup_excluded_from_medians(self):
        # Warmup 100/50 s, measured pairs 2/1 s then 4/3 s in alternating order.
        times = [0, 100, 100, 150, 150, 151, 151, 153, 153, 157, 157, 160]
        with patch.object(bench, "perf_counter", side_effect=times):
            result = bench._paired(
                "mock",
                2,
                lambda: 1,
                lambda: 1,
                lambda _: (np.ones((1, 2)), [0.0], {}),
                rtol=1e-9,
                agreement=1e-9,
            )
        self.assertEqual(result["median_ms"], {"baseline": 3000, "reuse": 2000})
        self.assertEqual(result["speedup"], 1.5)
        self.assertAlmostEqual(result["paired_speedup"]["median"], 5 / 3)
        self.assertAlmostEqual(result["paired_speedup"]["minimum"], 4 / 3)
        self.assertEqual(result["paired_speedup"]["maximum"], 2)

    def test_pair_before_replay_and_matching_input_validation(self):
        self.enterContext(patch.object(bench, "perf_counter", side_effect=range(8)))
        calls = []

        def check(_):
            calls.append("check")
            return np.ones((1, 1)), [0.0], {}

        bench._paired(
            "mock",
            1,
            lambda: calls.append("a"),
            lambda: calls.append("b"),
            check,
            rtol=1e-9,
            agreement=1e-9,
        )
        self.assertEqual(calls, ["a", "b", "check", "check", "b", "a", "check", "check"])
        for solve in (bench._dct, bench.solve_layers):
            with self.assertRaises(ValueError):
                solve(bench._section(2), -np.ones(4), np.ones((2, 4)))

    def test_invalid_fields_and_failed_solves_excluded(self):
        a, b = bench._section(3), np.ones((2, 9))
        with patch.object(bench, "solve_layers", side_effect=[0 * b, ArithmeticError("bad")]):
            layers = bench._layers("uniform", 1, a, np.ones(9), b)
        self.assertEqual(layers["errors"], {"reuse.residual": 1, "reuse.exception": 1})
        self.assertEqual(layers["trials"][0]["reuse"]["failed_indices"], [0, 1])
        bad = SimpleNamespace(x=np.zeros(9), dimension=1, converged=False)
        with patch.object(bench.ShiftedKrylov, "solve_many", return_value=[bad, bad]):
            shifts = bench._shifted(1, 3, 2)
        self.assertEqual(shifts["errors"]["reuse.convergence"], 2)
        self.assertEqual(shifts["errors"]["reuse.residual"], 2)
        for case in (layers, shifts):
            self.assertFalse(case["passed"])
            self.assertIsNone(case["median_ms"])
            self.assertIsNone(case["speedup"])
            self.assertIsNone(case["paired_speedup"])
            json.dumps(case, allow_nan=False)

    def test_bad_sizes(self):
        for kwargs in (dict(repeat=0), dict(repeat=True), dict(shifts=1), dict(layers=0)):
            with self.assertRaises(ValueError):
                bench.benchmark(**kwargs)
