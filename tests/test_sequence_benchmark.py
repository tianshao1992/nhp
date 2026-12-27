"""Exercise the sequence benchmark without external inputs or solver runtimes."""

import json
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from scipy.sparse.linalg import splu

from nhp import fem
from research.sparse_solvers import sequence_benchmark as bench


class SequenceBenchmarkTests(unittest.TestCase):
    @contextmanager
    def sequence(self, a, width=8, *, threads=1):
        self.assertEqual((width, threads), (8, 1))
        self.events.append("open")
        factor = splu(a.tocsc())

        def update(next_matrix):
            nonlocal factor
            self.events.append("refactor")
            if self.fault != "stale":
                factor = splu(next_matrix.tocsc())

        def solve(rhs):
            self.events.append("solve")
            x = factor.solve(rhs)
            if self.fault == "drop":
                x[:, 5] = 0
            return x

        solve.refactor = update
        try:
            yield solve
        finally:
            self.events.append("close")

    def setUp(self):
        self.events = []
        self.fault = None

    def test_same_wrapper_and_alternating_pairs(self):
        for backend, other in (("pardiso", "cudss"), ("cudss", "pardiso")):
            with (
                self.subTest(backend=backend),
                patch.object(fem, backend + "_sequence", self.sequence),
                patch.object(fem, other + "_sequence") as unused,
            ):
                self.events.clear()
                report = bench.benchmark(backend=backend, repeat=2)
                unused.assert_not_called()
                self.assertTrue(report["passed"])
                self.assertEqual(len(report["pattern_sha256"]), 64)
                self.assertEqual(len(report["reference_lu_nnz"]), 4)
                self.assertEqual(report["reference_order"], "MMD_AT_PLUS_A")
                json.dumps(report, allow_nan=False)
                self.assertEqual(self.events.count("open"), 15)
                self.assertEqual(self.events.count("close"), 15)
                self.assertEqual(self.events.count("solve"), 24)
                self.assertEqual(self.events.count("refactor"), 9)
                for i, row in enumerate(report["trials"]):
                    self.assertEqual(row["warmup"], i == 0)
                    self.assertEqual(row["order"][0], "baseline" if i % 2 == 0 else "reuse")
                    for key in row["order"]:
                        self.assertEqual(len(row[key]["relative_residuals"]), 32)
                        self.assertLessEqual(max(row[key]["vs_superlu"]), report["rtol"])
                        self.assertLessEqual(row[key]["vs_exact_k0"], report["rtol"])

    def test_stale_factors_and_missing_tiny_column_fail(self):
        with patch.object(fem, "pardiso_sequence", self.sequence):
            for self.fault in ("stale", "drop"):
                report = bench.benchmark(repeat=1)
                self.assertFalse(report["passed"])
                self.assertIsNone(report["speedup"])
                self.assertIsNone(report["median_ms"])
                for row in report["trials"]:
                    item = row["reuse"]
                    if self.fault == "drop":
                        self.assertEqual(item["failed_indices"], [5, 13, 21, 29])
                        self.assertEqual(item["failed_superlu_indices"], [5, 13, 21, 29])
                    else:
                        self.assertNotIn("failed_indices", row["baseline"])
                        self.assertEqual(min(item["failed_indices"]), 8)

    def test_missing_runtime_preserves_failures(self):
        with patch.object(fem, "pardiso_sequence", side_effect=OSError("missing runtime")):
            report = bench.benchmark(repeat=1)
        self.assertEqual(report["errors"], {"baseline.exception": 2, "reuse.exception": 2})
        self.assertFalse(report["passed"])
        self.assertIsNone(report["paired_speedup"])
        self.assertIn("missing runtime", report["trials"][1]["baseline"]["exception"])
        json.dumps(report, allow_nan=False)

    def test_rail_reference_order_and_real_load_selection(self):
        matrices, b, _ = bench._inputs("tridiagonal")
        with (
            patch.object(bench.data, "rail", return_value=(matrices[0], b, None)) as load,
            patch.object(fem, "pardiso_sequence", self.sequence),
        ):
            report = bench.benchmark(case="rail79841", repeat=1)
        load.assert_called_once_with(79841)
        self.assertTrue(report["passed"])
        self.assertEqual(report["reference_order"], "COLAMD")
        self.assertEqual(report["rhs"][0], "published_0")

    def test_invalid_options(self):
        for kwargs in (
            dict(case="unknown"),
            dict(backend="auto"),
            dict(repeat=0),
            dict(repeat=True),
        ):
            with self.assertRaises(ValueError):
                bench.benchmark(**kwargs)
