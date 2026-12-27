"""无需网络和大型矩阵 / Reduced fixtures for the industrial benchmark."""

import json
import os
import re
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse

from research.sparse_solvers import industrial, run
from research.sparse_solvers import industrial_data as data
from research.sparse_solvers.industrial import columns, problem
from research.sparse_solvers.solvers import errors


class IndustrialTests(unittest.TestCase):
    def setUp(self):
        # Keep the mocked output root private even when a campaign sets a run directory.
        self.enterContext(patch.object(os, "environ", os.environ.copy()))
        os.environ.pop("NHP_RUN_PARENT", None)

    def test_pause_only_between_gpu_measurements_and_outside_solver(self):
        system = problem("demo", sparse.eye(2), np.ones(2))
        row = dict(columns=1, total_ms=1, steps=0, residual=0, forward=0, passed=True)
        with patch.object(run, "measure", return_value=row), patch.object(run, "sleep") as wait:
            rows = run.bench(system, ["GPU-V", "CPU-V"], repeat=1, cooldown=2)
            self.assertIs(next(rows), row)
            wait.assert_not_called()
            self.assertEqual(len(list(rows)), 3)
            self.assertEqual(wait.call_count, 2)
            with self.assertRaises(ValueError):
                list(run.bench(system, ["GPU-V"], cooldown=-1))

    def test_documented_static_plan_without_data_or_devices(self):
        # Parse the published commands using the real CLI. 只展开配置，不启动求解。
        plan = Path(__file__).parents[1] / "research/benchmarks/industrial/README.md"
        commands = re.findall(r"^# S\d\d\n(python .+)$", plan.read_text(encoding="utf8"), re.M)
        self.assertEqual(len(commands), 9)
        groups = set()
        rows = 0
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(run, "FOLDER", Path(tmp)),
            patch.object(industrial, "measurements", return_value=[]) as solve,
        ):
            for command in commands:
                exe, flag, module, *args = shlex.split(command)
                self.assertEqual((exe, flag, module), ("python", "-m", industrial.__name__))
                with patch("sys.argv", [module, *args]):
                    industrial.main()
                cfg = solve.call_args.kwargs
                for key in cfg["cases"]:
                    for part in range(4 if key == "max" else 1):
                        for method in cfg["methods"]:
                            groups.add(
                                (key, part, method, cfg["width"], cfg["rtol"], cfg["maxiter"])
                            )
                            rows += cfg["repeat"] + 1
            self.assertEqual((len(groups), rows), (78, 302))
            self.assertEqual({g[0] for g in groups}, set(industrial.CASES))
            manifests = list(Path(tmp).glob("runs/*/run.json"))
            self.assertEqual(len(manifests), 9)
            self.assertTrue(all("finished" in json.loads(p.read_text()) for p in manifests))

    def test_interrupted_run_is_isolated(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "FOLDER", Path(tmp)):
            with self.assertRaises(InterruptedError), run.record("test", {}) as first:
                raise InterruptedError
            with run.record("test", {}) as second:
                self.assertNotEqual(first, second)
            self.assertNotIn("finished", json.loads((first / "run.json").read_text()))

    def test_cache_integrity_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(data, "FOLDER", Path(tmp)):
            with self.assertRaises(ValueError):
                data.source("../invalid")
            with self.assertRaises(FileNotFoundError):
                data.source("gyro")
            path = Path(tmp) / "gyro.mat"
            path.write_bytes(b"bad input")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                data.source("gyro", download=True)
            self.assertEqual(path.read_bytes(), b"bad input")

    def test_sparse_load_subset_and_order(self):
        b = sparse.csc_array(np.arange(27).reshape(3, 9))
        block = columns(b, 3)
        self.assertTrue(block.flags.f_contiguous)
        np.testing.assert_array_equal(block, b[:, [0, 4, 8]].toarray())
        np.testing.assert_array_equal(columns(np.arange(3), 1), np.arange(3)[:, None])
        with self.assertRaises(ValueError):
            columns(b, 10)

    def test_weak_equation_and_sensor(self):
        # A unit error can be entirely invisible in the unscaled norm.
        a = sparse.diags([1e12, 1.0])
        b = np.array([[1e12, 1e12], [1.0, 2.0]])
        system = problem("example", a, b, sparse.csr_matrix([[0, 1]]), width=2)
        x = system.reference.copy()
        x[1, 1] = 0
        result = errors(system, x)
        self.assertLess(result["residual"], 1e-8)
        self.assertGreater(result["scaled_residual"], 1e-6)
        self.assertEqual(result["output"], 1.0)
        self.assertAlmostEqual(result["forward"], 2 / np.sqrt(5))

    def test_manufactured_data_requires_explicit_unloaded_case(self):
        a = sparse.diags([2.0, 5.0, 9.0])
        with self.assertRaises(ValueError):
            problem("BenElechi1", a)
        with self.assertRaises(ValueError):
            problem("ct20stif", [[2, 1], [0, 1]])
        system = problem("ct20stif", a)
        np.testing.assert_allclose(system.b, a @ system.reference)

    @unittest.skipUnless(
        (data.FOLDER / "fenics_rail_79841.zip").exists(), "Optional published rail input"
    )
    def test_sum_of_rail_inputs_reproduces_a_constant_field(self):
        a, b, c = data.rail(79841)
        np.testing.assert_allclose(a @ np.ones(len(b)), 3484.8 * b.sum(axis=1), atol=1e-16)
        np.testing.assert_array_equal(c @ np.ones(len(b)), [1, 0, 0, 0, 0, 0])
