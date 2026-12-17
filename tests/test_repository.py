"""Public layout, CLI defaults and reproducible paper artifacts."""

import csv
import json
import pickle
import unittest
from pathlib import Path
from unittest.mock import patch

from nhp.models.rotor import ROTOR_MODEL
from nhp.solver import SolveInfo, SolverError
from nhp.tools.Benchmark import PROJECT
from nhp.tools.Experiment import argument_parser, parse_demo

ROOT = Path(__file__).resolve().parents[1]


class LayoutTests(unittest.TestCase):
    def test_default_output_follows_script_and_honors_override(self):
        script = ROOT / "demo/1_gap_1d.py"
        with patch("sys.argv", ["demo", "--derivatives", "analytic"]):
            args = parse_demo(argument_parser("test", integration="event"), script)
        self.assertEqual(args.output, ROOT / "demo/results/1_gap_1d/analytic/event")
        with patch("sys.argv", ["demo", "--output", "local"]):
            args = parse_demo(argument_parser("test"), script)
        self.assertEqual(args.output, Path("local"))

    def test_rotor_model_defaults_to_repository_matlab(self):
        self.assertEqual(ROTOR_MODEL, ROOT / "matlab.mat")
        self.assertEqual(PROJECT / ROTOR_MODEL.name, ROTOR_MODEL)

    def test_solver_diagnostics_cross_process_boundary(self):
        info = SolveInfo(False, 5, 3.0, 4.0, 0.1, None, 2, "failed step")
        self.assertEqual(pickle.loads(pickle.dumps(SolverError(info))).info, info)

    def test_catalog_links_and_executed_outputs(self):
        root = ROOT / "examples"
        with (root / "catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for field in ("key", "folder"):
            self.assertEqual(len({r[field] for r in rows}), len(rows))
        self.assertGreaterEqual(len(rows), 30)
        for row in rows:
            with self.subTest(case=row["folder"]):
                case = root / row["folder"]
                self.assertTrue((case / "README.md").is_file())
                if row["kind"] == "待输入":
                    continue
                self.assertTrue((case / "run.py").is_file())
                book = json.loads((case / "notebook.ipynb").read_text(encoding="utf8"))
                cells = [c for c in book["cells"] if c["cell_type"] == "code"]
                self.assertTrue(all(c["execution_count"] for c in cells))
                outputs = [out for c in cells for out in c["outputs"]]
                self.assertFalse(any(o["output_type"] == "error" for o in outputs))
                images = sum("image/png" in o.get("data", {}) for o in outputs)
                self.assertGreater(images, 0)
                self.assertEqual(images, len(list((case / "results").glob("*.png"))))
                self.assertTrue(any((case / "results").glob("*.csv")))
