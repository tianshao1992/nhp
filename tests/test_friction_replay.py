"""Open sections, impulse correction, and independent time-domain work checks."""

import csv
import io
import unittest
from contextlib import nullcontext
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np

study = import_module("papers.2003_friction_interface.friction_replay")


class ReplayTests(unittest.TestCase):
    def test_free_motion_has_no_friction_work(self):
        trial = study.Replay(50)
        trial.delta = np.full(2, -10.0)
        phase = 1.3
        response = np.linalg.solve(
            trial.K - np.eye(3) + 1j * trial.D, trial.drive * np.exp(1j * phase)
        )
        initial = np.r_[response.real, -response.imag]
        estimates = []
        for n in (256, 1024):
            root, row = trial.solve(initial, phase, n, eps=1e-6)
            estimates.append(np.linalg.norm(root - initial))
            self.assertEqual(row["closed"] + row["slip"] + row["switches"], 0)
            self.assertEqual(row["work_uJ"], 0.0)
            self.assertGreater(row["damping_uJ"], 0.0)
            self.assertLess(row["balance_uJ"], 1e-8)
            self.assertAlmostEqual(row["open_area_time"], 1.0)
        self.assertLess(estimates[1], estimates[0] / 15)

    def test_half_step_sensitivity_against_event_shooting(self):
        a, b, c, d = study.phase_check([1024])
        for row in (a, b, c, d):
            self.assertFalse(row["failure"])
            self.assertLess(row["closure_um"], 1e-8)
            self.assertLess(abs(row["normal_um"] - row["event_normal_um"]), 5e-5)
            self.assertEqual(row["switches"], 6)
            self.assertEqual(row["work_uJ"], 0.0)
        # Small one-sided mismatch alone does not control the period matrix.
        self.assertLess(max(a["sided_error"], c["sided_error"]), 1e-4)
        self.assertGreater(abs(a["radius"] - c["radius"]), 2.0)
        for row in [b, d]:
            self.assertLess(abs(row["radius"] - row["event_radius"]), 0.01)

    def test_friction_work_and_batch_permutation(self):
        # Rounded H15 initializer for the k=192 branch. This is not a reference answer.
        phase = 4.074252972624263
        seed = np.array([-0.401947, -0.429849, -0.443828, -0.087225, 0.430900, 0.622645])
        trial = study.Replay(192.0)
        _, raw = trial.solve(seed, phase, 2048, align=False, eps=1e-6)
        _, aligned = trial.solve(seed, phase, 2048, impulse=False, eps=1e-6)
        root, row = trial.solve(seed, phase, 2048, eps=1e-6)
        self.assertGreater(abs(raw["work_uJ"] - aligned["work_uJ"]), 1e-5)
        self.assertLess(row["balance_uJ"], aligned["balance_uJ"] / 50)
        self.assertLess(row["balance_uJ"], 1e-6)
        self.assertGreater(row["work_uJ"], 0.0)
        self.assertAlmostEqual(row["normal_um"], 0.1204902, places=5)
        # Each batch column must use its own gap, friction limit and history.
        batch = np.column_stack([root, seed])
        direct = trial.propagate(batch, phase, 2048)
        reverse = trial.propagate(batch[:, ::-1], phase, 2048)
        np.testing.assert_allclose(direct[0], reverse[0][:, ::-1], atol=1e-10, rtol=0)
        self.assertAlmostEqual(row["work_uJ"], direct[2], places=9)
        self.assertEqual(row["switches"], 6)
        self.assertEqual(row["slip"], 0)
        _, fine = trial.solve(seed, phase, 8192, eps=1e-6)
        self.assertGreater(fine["slip"], 0)
        self.assertLess(fine["balance_uJ"], row["balance_uJ"] / 10)

    def test_reject_invalid_steps_and_cuts(self):
        trial = study.Replay(50)
        seed = np.zeros(6)
        with self.assertRaisesRegex(ArithmeticError, "open"):
            trial.solve(seed, 0.0, 128)
        with self.assertRaisesRegex(ValueError, "aligned"):
            trial.solve(seed, 0.0, 128, align=False, impulse=True)
        for bad in (0, 64.5):
            with self.assertRaises(ValueError):
                trial.solve(seed, 0.0, bad)
        with self.assertRaises(ValueError):
            trial.solve(seed, 0.0, 128, eps=0.0)
        for bad in [seed, np.full((6, 1), np.nan), np.zeros((6, 0))]:
            with self.assertRaises(ValueError):
                trial.propagate(bad, 0.0, 128)

    @unittest.skipUnless(find_spec("matplotlib"), "requires paper output helpers")
    def test_csv_preserves_failures_in_either_order(self):
        trial = study.Replay(1e4)
        failed = study.attempt(trial, np.zeros(6), 0.0, 512, True, True, 1e-6)
        self.assertIn("open", failed["failure"])
        good = dict(steps=2048, radius=1.2, failure="")
        for rows in ([failed, good], [good, failed]):
            stream = io.StringIO()
            with (
                patch("papers.output.folder", return_value=Path()),
                patch.object(Path, "open", return_value=nullcontext(stream)),
            ):
                study.save("cases", rows)
            records = sorted(
                csv.DictReader(io.StringIO(stream.getvalue())), key=lambda row: int(row["steps"])
            )
            self.assertEqual(records[0]["radius"], "")
            self.assertIn("open", records[0]["failure"])
            self.assertEqual(records[1]["radius"], "1.2")
            self.assertEqual(records[1]["failure"], "")
