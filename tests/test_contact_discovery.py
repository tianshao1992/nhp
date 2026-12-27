"""Separate harmonic root discovery from a posteriori reference matching."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nhp.analysis import ContactStep
from nhp.fem import ContactHarmonics
from research.sparse_solvers.contact_branch import CASES, crossing
from research.sparse_solvers.contact_discovery import _coverage, discover, find_pair
from research.sparse_solvers.contact_harmonics import chain


class ContactDiscoveryTests(unittest.TestCase):
    def test_one_loading_path_finds_two_equilibria_without_shooting(self):
        solver = ContactHarmonics(*chain(4))
        targets = [562.6, 562.62, 562.645]
        with patch(
            "research.sparse_solvers.contact_refinement.reference_path",
            side_effect=AssertionError("reference leak"),
        ):
            arc, seeds = find_pair(solver, targets, 95)
        self.assertGreater(max(r["k"] for r in arc), max(targets))
        self.assertLessEqual(arc[-1]["k"], min(targets))
        self.assertTrue(all(r["residual"] <= 1e-10 for r in arc))
        self.assertEqual(solver.factorizations, 96)
        for k in targets:
            a, b = seeds[k]["out"], seeds[k]["return"]
            self.assertLess(max(a.field_residual, b.field_residual), 1e-8)
            self.assertGreater(np.max(abs(a.displacement - b.displacement)), 1e-5)

    def test_intersection_at_shared_endpoint_counted_only_once(self):
        case = CASES[31]
        d = np.zeros((32, 2))
        with patch("research.sparse_solvers.contact_branch.correct") as correct:
            correct.return_value.displacement = d
            for left, right in [(1, 3), (3, 1)]:
                self.assertIsNotNone(crossing(None, case, 2, (left, d), (2, d)))
                self.assertIsNone(crossing(None, case, 2, (2, d), (right, d)))
            self.assertEqual(correct.call_count, 2)
            correct.return_value.displacement = d + 1
            with self.assertRaisesRegex(ArithmeticError, "bracket"):
                crossing(None, case, 2, (1, d), (3, d))

    def test_repeated_or_unverified_roots_do_not_increase_coverage(self):
        first = dict(accepted=True, reference=0)
        failed = dict(accepted=False, reference=1)
        unclear = dict(accepted=True, reference=None)
        self.assertEqual(_coverage([first, first, failed, unclear]), 1)
        self.assertEqual(_coverage([first, dict(accepted=True, reference=1)]), 2)
        self.assertEqual(_coverage([unclear, failed]), 0)

    def test_no_reference_or_prescribed_sequence_even_on_partial_failure(self):
        seed = SimpleNamespace(displacement=np.zeros((96, 2), complex))
        pair = {562.6: {"out": seed, "return": seed}}

        def stop_after_first(*args, **kwargs):
            self.assertIsNone(kwargs.get("expected_modes"))
            self.assertIs(kwargs["initial"], seed.displacement)
            cycle = SimpleNamespace(sliding_fraction=0.2, loss=0.1)
            kwargs["on_step"](ContactStep(95, cycle, ("open",), starts=(0.0,)))
            raise np.linalg.LinAlgError("test failure")

        with (
            TemporaryDirectory() as tmp,
            patch("research.sparse_solvers.contact_discovery.find_pair", return_value=([], pair)),
            patch("nhp.analysis.AdaptiveContact.solve", side_effect=stop_after_first),
            patch(
                "research.sparse_solvers.contact_refinement.reference_path",
                side_effect=AssertionError("reference leak"),
            ),
        ):
            rows, _ = discover(Path(tmp), [562.6], [95, 127])
            self.assertEqual([r["side"] for r in rows], ["out", "return"])
            self.assertFalse(any(r["accepted"] for r in rows))
            with (Path(tmp) / "paths.csv").open(encoding="utf-8", newline="") as report:
                failed = list(csv.DictReader(report))
            self.assertEqual(len(failed), 2)
            for row in failed:
                self.assertEqual((row["order"], row["failed_order"]), ("95", "127"))
                self.assertEqual(row["error"], "test failure")

    def test_invalid_targets_rejected_before_any_solve(self):
        for targets in ([], [562.6, 562.6], [-1], [np.nan]):
            with self.assertRaises(ValueError):
                find_pair(None, targets, 95)
        with self.assertRaises(ValueError):
            find_pair(None, [562.6], 7)
