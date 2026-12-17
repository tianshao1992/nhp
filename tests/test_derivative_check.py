"""Validate the public comparison demo without asserting machine-specific speedups."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from demo.compare_derivatives import cases
from nhp.tools.DerivativeCheck import compare
from nhp.tools.Display import plot_derivatives


class ComparisonTests(unittest.TestCase):
    def test_cubic_derivatives_and_paired_timings(self):
        row, trials = compare(*next(cases()), repeat=2)
        self.assertEqual(row["case"], "Cubic")
        for field in ("rel_q", "rel_F", "rel_J", "rel_DvJ"):
            self.assertLess(row[field], 1e-12)
        self.assertLess(row["ad_fd_6"], 1e-7)
        self.assertEqual(row["analytic_iterations"], row["ad_iterations"])
        counts = Counter((r["stage"], r["method"]) for r in trials)
        self.assertEqual(len(counts), 7)
        self.assertEqual(set(counts.values()), {2})
        for stage, method in counts:
            times = [r["ms"] for r in trials if r["stage"] == stage and r["method"] == method]
            self.assertGreater(min(times), 0)
            self.assertEqual(row[f"{method}_{stage}_ms"], np.median(times))
        with TemporaryDirectory() as folder, patch("nhp.tools.Display.plt.show") as show:
            path = Path(folder) / "compare.png"
            fig = plot_derivatives([row], path=path)
            self.assertTrue(path.is_file())
            self.assertEqual(len(fig.axes), 4)
            show.assert_not_called()

    def test_high_stiffness_stencil_is_sensitive_to_step_size(self):
        case = next(case for case in cases() if getattr(case[3], "k", None) == 1e8)
        row, _ = compare(*case, repeat=1)
        self.assertLess(row["rel_J"], 1e-7)
        self.assertLess(row["rel_DvJ"], 1e-7)
        for method in ("analytic", "ad"):
            self.assertGreater(row[f"{method}_fd_6"], 1e-2)
            self.assertLess(row[f"{method}_fd_9"], 1e-4)
