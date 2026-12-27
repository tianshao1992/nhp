"""Separate harmonic root discovery from a posteriori reference matching."""

import csv
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nhp.analysis import AdaptiveContact, ContactStep
from nhp.analysis.contact_cycle import _inspect
from nhp.analysis.contact_order import _timing
from nhp.fem import ContactHarmonics
from research.sparse_solvers.contact_branch import (
    CASES,
    Point,
    branch,
    crossing,
    extend_flanks,
    maximum_sensitivity,
    transfer_maximum,
)
from research.sparse_solvers.contact_discovery import _coverage, discover, find_pair
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_replay import Reference, time_maximum
from research.sparse_solvers.contact_survey import (
    follow_maximum,
    intersections,
    local_arcs,
    scan,
    transfer_arcs,
)
from research.sparse_solvers.contact_validation import (
    _candidates,
    _first_maximum,
    _recheck,
    assess,
    locate,
    matching,
    validate,
)


class ContactDiscoveryTests(unittest.TestCase):
    def test_retrace_freezes_h159_targets_but_counts_later_orders(self):
        case = replace(CASES[31], order=95)
        module = "research.sparse_solvers.contact_validation."
        seed = SimpleNamespace(displacement=np.zeros((32, 2)))

        def walk(solver, fine, k, d, **options):
            yield Point(k, d, 1, 0)
            yield Point(100 + fine.order, d, 0, 0, "max")
            yield Point(110, d, -1, 0)

        with (
            patch(module + "scan", return_value=[]),
            patch(module + "intersections", return_value=[seed]),
            patch(module + "correct", return_value=seed),
            patch(module + "branch", walk),
        ):
            arcs, anchor, peak, keys = locate(
                None, case, (100, 500), 10, (0.0001,), retrace_from=10, restart=223
            )
            self.assertEqual([c.order for c, _ in arcs], [95, 127, 159, 191, 223])
            self.assertEqual(anchor.order, 159)
            self.assertEqual(peak.k, 259)
            self.assertEqual(keys, [259 * (1 - 0.0001)])
            with self.assertRaisesRegex(ValueError, "origin"):
                locate(None, case, (100, 500), 10, retrace_from=100)
        with self.assertRaisesRegex(ArithmeticError, "Incomplete"):
            _first_maximum(arcs[-1][1][:-1], 0.02)
        with self.assertRaisesRegex(ArithmeticError, "Unexpected"):
            _first_maximum([peak, peak], 0.02)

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

        # H95 的最大采样值低于目标，但同一弧步内藏有两个根。
        target = 562.7129
        self.assertLess(max(r["k"] for r in arc), target)
        case = replace(CASES[31], order=95)
        d = seeds[562.6]["out"].displacement
        points = list(branch(solver, case, 562.6, d, bounds=(562.6, 563)))
        (turn,) = (p for p in points if p.turn)
        self.assertEqual(turn.turn, "max")
        self.assertAlmostEqual(turn.k, 562.71305837, delta=2e-6)
        self.assertLess(abs(turn.slope), 1e-7)
        self.assertLess(turn.residual, 1e-11)
        self.check_gradient(solver, case, turn)
        tip = crossing(solver, case, turn.k, (points[0].k, points[0].d), (turn.k, turn.d))
        np.testing.assert_array_equal(tip.displacement, turn.d)
        self.assertLess(tip.field_residual, 1e-8)
        kn, width, slope, reference = time_maximum(CASES[31], turn.k, tip)
        self.assertEqual(reference.displacement.shape, tip.displacement.shape)
        with patch("research.sparse_solvers.contact_replay._audit", return_value={"passed": False}):
            with self.assertRaisesRegex(ArithmeticError, "Invalid or nonlocal"):
                time_maximum(case, turn.k, tip)
        self.assertAlmostEqual(kn, 562.647867, delta=2e-5)
        self.assertLess(abs(slope), 1e-5)
        self.assertGreater(width, 0)
        self.assertLess(reference.plus_one_distance, 1e-6)
        self.assertLess(reference.phase, 1e-8)
        self.assertEqual(intersections(solver, case, points, 562.75), [])
        roots = intersections(solver, case, points, target)
        self.assertEqual(len(roots), 2)
        self.assertGreater(np.max(abs(roots[0].displacement - roots[1].displacement)), 1e-6)
        self.assertTrue(all(root.field_residual < 1e-8 for root in roots))
        # The inserted maximum itself can be the first exit, even when both
        # sampled endpoints are inside the window. Do not include the return.
        clipped = list(branch(solver, case, 562.6, d, bounds=(562.6, target)))
        self.assertEqual(clipped[-1].turn, "max")
        self.assertEqual(len(intersections(solver, case, clipped, target)), 1)
        track = list(
            local_arcs(solver, case, points, [127], offset=1.5e-4, step=2.5e-5, targets=[target])
        )
        self.assertEqual([c.order for c, _ in track], [95, 127])
        fine, path = track[-1]
        self.assertAlmostEqual(max(p.k for p in path), 562.664336, delta=2e-5)
        self.assertEqual(intersections(solver, fine, path, target), [])
        # The fixed-k roots disappear, but the directed turn can still be
        # carried to a finer harmonic space without any fixed-k initialization.
        with patch(
            "research.sparse_solvers.contact_survey.correct", side_effect=AssertionError("LM")
        ):
            _, (_, lifted), (_, higher) = list(
                transfer_arcs(solver, case, points, [127, 159], targets=[target])
            )
        tip = next(p for p in path if p.turn)
        self.assertAlmostEqual(lifted[1].k, tip.k, delta=2e-6)
        np.testing.assert_allclose(lifted[1].d, tip.d, atol=1e-10, rtol=0)
        self.assertAlmostEqual(higher[1].k, 562.651802, delta=2e-5)
        self.assertEqual(intersections(solver, fine, lifted, target), [])
        # 同一 H127 局部峰，窄截面需要向外延伸才能覆盖更低的刚度。
        lower = 562.61
        self.assertTrue(max(lifted[0].k, lifted[-1].k) > lower)
        _, (_, widened) = transfer_arcs(
            solver, case, points, [127], targets=[lower], extend=True, fallback=False
        )
        self.assertGreater(len(widened), 3)
        self.assertLess(max(widened[0].k, widened[-1].k), lower)
        _, (_, baseline) = local_arcs(
            solver, case, points, [127], targets=[lower], offset=1.9e-4, step=2.5e-5
        )
        expected = intersections(solver, fine, baseline, lower)
        actual = intersections(solver, fine, widened, lower)
        self.assertEqual(len(expected), 2)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a.displacement, b.displacement, rtol=0, atol=1e-9)
        with self.assertRaisesRegex(ArithmeticError, "Unresolved transfer"):
            list(transfer_arcs(solver, case, points, [127], width=1e-10, fallback=False))
        with patch(
            "research.sparse_solvers.contact_survey.transfer_maximum",
            side_effect=ArithmeticError("chart"),
        ):
            _, (_, recovered) = transfer_arcs(solver, case, points, [127])
        backup = next(p for p in recovered if p.turn)
        self.assertEqual(backup.fallback, "chart")
        self.assertAlmostEqual(backup.k, tip.k, delta=2e-6)

        with self.assertRaisesRegex(ValueError, "Local targets"):
            list(local_arcs(solver, case, points, [127], offset=1.5e-4, targets=[550]))
        with self.assertRaisesRegex(ArithmeticError, "budget"):
            list(branch(solver, case, 562.6, d, bounds=(562.6, 563), limit=1))

    def check_gradient(self, solver, case, turn):
        slopes = maximum_sensitivity(solver, case, turn)
        self.assertEqual(set(slopes), {"kt", "preload", "mu"})
        _, base = _inspect(case.law(turn.k), turn.d, matrix_free=True)
        # Keep the identical section and solver at h=0. A tiny offset biases one-sided slopes.
        center = transfer_maximum(solver, case, turn)[1]
        for name, slope in slopes.items():
            for step in (1e-5, 5e-6):
                shifts = []
                for sign in (-1, 1):
                    value = getattr(case, name) * (1 + sign * step)
                    changed = replace(case, **{name: value})
                    peak = transfer_maximum(solver, changed, turn)[1]
                    _, events = _inspect(changed.law(peak.k), peak.d, matrix_free=True)
                    self.assertLess(_timing(base, events)[1], 0.02)
                    shift = np.log(peak.k / center.k) / (sign * step)
                    self.assertAlmostEqual(slope, shift, delta=1e-7 + abs(slope) * 1e-3)
                    shifts.append(shift)
                self.assertAlmostEqual(slope, np.mean(shifts), delta=1e-7 + abs(slope) * 1e-5)
        with self.assertRaisesRegex(ValueError, "positive"):
            maximum_sensitivity(solver, replace(case, preload=0), turn)
        with self.assertRaisesRegex(ArithmeticError, "equilibrium"):
            maximum_sensitivity(solver, case, replace(turn, k=turn.k * 1.1))

    def test_extend_only_uncovered_flanks_and_reverse_left_slopes(self):
        arc = [Point(9, None, 1, 0), Point(10, None, 0, 0, "max"), Point(8, None, -1, 0)]
        module = "research.sparse_solvers.contact_branch._walk"
        with patch(module, return_value=[(Point(7, None, -2, 0), None)]) as walk:
            self.assertEqual(extend_flanks(None, None, arc, 9.5), arc)
            walk.assert_not_called()
            extended = extend_flanks(None, None, arc, 9)
            walk.assert_called_once()
            self.assertIs(walk.call_args.kwargs["previous"], arc[1])
        self.assertEqual([p.k for p in extended], [7, 9, 10, 8])
        self.assertEqual([p.slope for p in extended], [2, 1, 0, -1])
        for k, slope in ((8, 1), (9, -1), (8, 0), (np.nan, -1)):
            with patch(module, return_value=[(Point(k, None, slope, 0), None)]):
                with self.assertRaisesRegex(ArithmeticError, "Reversal"):
                    extend_flanks(None, None, arc, 6)
        with patch(module, return_value=[(Point(7, None, -2, 0), None)]):
            with self.assertRaisesRegex(ArithmeticError, "budget"):
                extend_flanks(None, None, arc, 6, limit=1)

    def test_failed_extension_retries_existing_sections_without_partial_points(self):
        tip = Point(10, np.zeros((32, 2)), 0, 0, "max")
        wide = [Point(8, None, 1, 0), tip, Point(8, None, -1, 0)]
        narrow = [replace(wide[0], k=9.9), tip, wide[-1]]
        module = "research.sparse_solvers.contact_survey."
        with (
            patch(module + "transfer_maximum", side_effect=[narrow, narrow, wide]) as transfer,
            patch(module + "extend_flanks", side_effect=ArithmeticError("Reversal")) as extend,
        ):
            _, (_, result) = transfer_arcs(
                None, CASES[31], wide, [63], targets=[9], extend=True, fallback=False
            )
        self.assertIs(result, wide)
        self.assertEqual(transfer.call_count, 3)
        extend.assert_called_once()

    def test_no_prescribed_crossing_count_or_fold(self):
        case = replace(CASES[31], omega=1.405, preload=0.145, step=3e-4)
        solver = ContactHarmonics(*chain(4))
        points = list(scan(solver, case, [10.0, 10.1], limit=5))
        self.assertFalse(any(p.turn for p in points))
        for k in (10.0, 10.05):
            self.assertEqual(len(intersections(solver, case, points, k)), 1)
        with self.assertRaisesRegex(ValueError, "first maximum"):
            list(follow_maximum(solver, case, points, [63]))

    def test_multiple_crossings_and_repeated_roots(self):
        def pt(k, x):
            return Point(k, np.full((2, 2), x), 0, 0)

        points = [pt(1, 0), pt(3, 2), pt(1, 4), pt(3, 6)]
        with patch("research.sparse_solvers.contact_branch.correct") as solve:
            solve.side_effect = lambda _, law, h, seed, **kw: SimpleNamespace(
                displacement=seed, field_residual=0
            )
            roots = intersections(None, CASES[31], points, 2)
            self.assertEqual([r.displacement[0, 0] for r in roots], [1, 3, 5])
            with self.assertRaisesRegex(ArithmeticError, "repeated"):
                intersections(None, CASES[31], points[:2] + points[:1], 2)

    def test_always_open_moves_in_stiffness_only(self):
        case = replace(CASES[31], preload=-100.0, step=3e-4)
        solver = ContactHarmonics(*chain(4))
        arc = list(scan(solver, case, [10.0, 10.1], 5))
        (root,) = intersections(solver, case, arc, 10.05)
        np.testing.assert_allclose(root.displacement, arc[0].d, atol=1e-13, rtol=0)
        self.assertLess(root.field_residual, 1e-10)

    def test_replay_does_not_confuse_probe_vetoes_with_the_original_policy(self):
        policy = AdaptiveContact((1, 3, 5, 7, 9), probe=2)
        events = (("open", 1.0), ("positive", 1.02))
        steps = []
        for h, reason in zip(
            policy.orders, ("initial", "match", "probe", "match", "match"), strict=True
        ):
            steps.append(
                ContactStep(
                    h,
                    None,
                    ("open", "positive"),
                    starts=(1.0, 1.021 if h < 7 else 1.02),
                    coefficients=1e-6 if h > 1 else None,
                    reason=reason,
                )
            )
        row = assess(steps, [(0, events)], policy, index=0, complete=True)
        self.assertEqual((row["once_order"], row["twice_order"], row["last_order"]), (3, 5, 9))
        self.assertFalse(row["twice_match"])
        self.assertTrue(row["last_match"])
        self.assertEqual(matching(events, [(0, events), (1, events)], policy), [0, 1])
        self.assertEqual(matching(events, [], policy), [])

    def test_ambiguous_and_incomplete_replays_never_count_as_matches(self):
        events = (("open", 1.0), ("positive", 1.02))
        d = np.ones((4, 2))
        step = ContactStep(3, None, ("open", "positive"), 0, starts=(1.0, 1.02), reason="match")
        ref = Reference(
            events=events,
            displacement=d,
            radius=0.9,
            growth=-0.1,
            plus_one_distance=0.1,
            phase=0,
            closure=0,
            fd_radius=None,
            fd_step=None,
            fd_scheme=None,
            fd_change=None,
            fd_coarse=None,
            flow_error=0.0,
            flow_radius=0.9,
            fd_fine=None,
        )
        group = [
            (dict(k=1, index=i, accepted=True), [step, step], SimpleNamespace(displacement=d))
            for i in range(2)
        ]
        for second in (ref, ArithmeticError("missing orbit")):
            with patch(
                "research.sparse_solvers.contact_validation.replay", side_effect=[ref, second]
            ):
                a, b = _recheck(None, group, AdaptiveContact((1, 3)), False)
            self.assertEqual(a["complete"], second is ref)
            self.assertIsNone(a["fd_scheme"])
            self.assertEqual(a["matches"], 2 if second is ref else 1)
            for row in [a, b]:
                self.assertFalse(row["verified"])
                for name in ("displacement", "once", "twice", "last"):
                    self.assertFalse(row[name + "_match"])

    def test_no_initial_bracket_preserves_the_requested_denominator(self):
        case = replace(CASES[31], order=95)
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ArithmeticError, "Incomplete bracket"):
                with patch("research.sparse_solvers.contact_validation.scan", return_value=[]):
                    validate(Path(tmp), case, offsets=(2e-4, 1e-4))
            with (Path(tmp) / "coverage.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([float(r["offset"]) for r in rows], [2e-4, 1e-4])
            self.assertEqual(sum(int(r["expected"]) for r in rows), 4)
            self.assertTrue(
                all(not r["k"] and not r["found"] and r["verified"] == "0" for r in rows)
            )

    def test_failed_search_does_not_disappear_from_coverage(self):
        case = replace(CASES[31], order=95)
        fine = replace(case, order=159)
        tip = Point(10.0, None, 0, 0, "max")
        end = Point(9.9, None, 0, 0)
        arc = [(fine, [end, tip, end])]
        ref = SimpleNamespace(plus_one_distance=0, phase=0, closure=0)
        module = "research.sparse_solvers.contact_validation."
        with (
            TemporaryDirectory() as tmp,
            patch(module + "locate", return_value=(arc, fine, tip, [9.999])),
            patch(module + "intersections", side_effect=ArithmeticError("lost bracket")),
            patch(module + "correct"),
            patch(module + "time_maximum", return_value=(10, 1, 0, ref)),
        ):
            validate(Path(tmp), case, offsets=(1e-4,))
            with (Path(tmp) / "coverage.csv").open() as f:
                (row,) = csv.DictReader(f)
            self.assertEqual(row["search_error"], "lost bracket")
            self.assertEqual((row["expected"], row["found"], row["verified"]), ("2", "", "0"))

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

    def test_retry_search_preserves_pairs_and_separates_uncovered_targets(self):
        end, tip = Point(9.9, None, 0, 0), Point(10.0, None, 0, 0, "max")
        arcs = [(replace(CASES[31], order=h), [end, tip, end]) for h in (159, 191, 223, 255)]
        module = "research.sparse_solvers.contact_validation."
        calls = []

        def roots(_, case, points, k):
            calls.append((case.order, k))
            if k == 9.99 and case.order == 223:
                return []
            return [k, -k]

        with (
            patch(module + "transfer_arcs", return_value=iter(arcs)),
            patch(module + "intersections", roots),
        ):
            counts, pairs = _candidates(None, arcs[:1], [1.0, 9.96, 9.99], 223, 255)
        self.assertNotIn(1.0, pairs)
        self.assertIn("range", counts[0]["error"])
        self.assertNotIn((255, 9.96), calls)
        self.assertEqual([r["count"] for r in counts if r["k"] == 9.99], [2, 2, 0, 2])
        self.assertEqual([pairs[k][0].order for k in (9.96, 9.99)], [223, 255])

    def test_failed_group_bracket_does_not_discard_a_narrower_target(self):
        end, tip = Point(9.9, None, 0, 0), Point(10.0, None, 0, 0, "max")
        arcs = [(replace(CASES[31], order=h), [end, tip, end]) for h in (159, 191)]
        module = "research.sparse_solvers.contact_validation."

        def follow(*args, targets, extend):
            if 9.92 in targets:
                raise ArithmeticError("unresolved flank")
            yield from arcs

        with (
            patch(module + "transfer_arcs", follow),
            patch(module + "intersections", return_value=[1, 2]),
        ):
            counts, pairs = _candidates(None, arcs[:1], [9.92, 9.99], 191, 191)
        self.assertEqual(list(pairs), [9.99])
        self.assertTrue(any(r["error"] == "unresolved flank" for r in counts))

    def test_restart_uses_new_seeds_but_preserves_target_and_audit_tolerance(self):
        case = replace(CASES[31], order=95)
        tip = Point(10.0, None, 0, 0, "max")
        end = Point(9.9, None, 0, 0)
        arcs = [(replace(case, order=h), [end, tip, end]) for h in (159, 191, 223)]
        module = "research.sparse_solvers.contact_validation."
        ref = SimpleNamespace(plus_one_distance=0, phase=0, closure=0)
        with (
            TemporaryDirectory() as tmp,
            patch(module + "locate", return_value=(arcs[:1], arcs[0][0], tip, [])),
            patch(module + "transfer_arcs", return_value=iter(arcs)),
            patch(module + "intersections", side_effect=[["a", "b"], [], ["c", "d"]]),
            patch(
                module + "solve_path", return_value=(dict(k=9.999, accepted=False), [], None)
            ) as solve,
            patch(module + "_recheck", return_value=[]) as audit,
            patch(module + "correct"),
            patch(module + "time_maximum", return_value=(10, 1, 0, ref)) as time_check,
        ):
            validate(
                Path(tmp),
                case,
                targets=[9.999],
                restart_order=191,
                retry_until=223,
                stop_duration=0.01,
            )
            with (Path(tmp) / "counts.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["count"] for r in rows], ["2", "0", "2"])
            self.assertEqual([c.args[4] for c in solve.call_args_list], ["c", "d"])
            self.assertEqual(solve.call_args.args[2].order, 223)
            self.assertEqual(solve.call_args.args[3], 9.999)
            self.assertEqual(solve.call_args.args[5].duration_rtol, 0.01)
            self.assertEqual(solve.call_args.args[5].orders[0], 223)
            self.assertEqual(audit.call_args.args[2].duration_rtol, 0.02)
            self.assertEqual(time_check.call_args.args[0].order, 159)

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
            cycle = SimpleNamespace(sliding_fraction=0.2, loss=0.1, normal_margin=0.3)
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
