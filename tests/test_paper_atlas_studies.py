"""No external mesh or installed scientific libraries needed for these paper report checks."""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from papers.atlas_experiments import FOLDERS, ORDER, STDOUT, plan
from papers.atlas_history import compare_entry
from papers.atlas_scatter import count_panel, figure_data, observation, scatter
from papers.atlas_studies import (
    chart_spec,
    excerpt,
    findings,
    port_check,
    printed,
    render,
    status_rows,
    write_rows,
)
from papers.atlas_study_compare import flags, paired
from papers.atlas_study_notes import STUDIES


class StudyAtlasTests(unittest.TestCase):
    def test_manifest_and_plot_fields(self):
        self.assertEqual(set(FOLDERS), set(STUDIES))
        self.assertEqual(set(plan()), set(ORDER))
        self.assertEqual({k for k, s in STUDIES.items() if s.table == "@stdout"}, STDOUT)
        for k, study in STUDIES.items():
            with self.subTest(k=k):
                cols = study.columns.split()
                self.assertIn(study.x, cols)
                self.assertIn(study.y, cols)
                data = [{x: str(i + 1) for x in cols} for i in range(13)]
                chart = scatter(study, data)
                self.assertTrue(ET.fromstring(chart).tag.endswith("svg"))
                self.assertIn("13", observation(study, data))
                self.assertLessEqual(len(excerpt(study, data)[1]), 12)
        for ids in (["bad"], [], [ORDER[0], ORDER[0]]):
            with self.assertRaises(ValueError):
                plan(ids)

    def test_duplicate_and_incomplete_blocks(self):
        base = "rho=1.1 one=1.5 two=1.2 fixed=1 impulse=1.25 frozen=0.5"
        lines = [f"{i}/{i + 4} {base}" for i in range(4)]
        rows = printed("jenkins_ring", "\n".join(lines))
        self.assertEqual(rows[2]["pair"], "2/6")
        for group in (
            lines[:3],
            lines[:3] + lines[:1],
            [x + " rho=2" for x in lines],
            [x.replace("1.1", "nan") for x in lines],
        ):
            with self.assertRaises(ValueError):
                printed("jenkins_ring", "\n".join(group))

    def test_feedback_cases_and_optional_warnings(self):
        lines = ["prescribed joint radius 0.1"]
        for gain, coupling in [(1, 0), (0, 1), (1, 1)]:
            lines.extend(
                [f"k, gain {coupling} {gain} structural radius .98", "return error 0 FD error 1e-8"]
            )
        rows = printed("jenkins_feedback", "\n".join(lines))
        self.assertEqual([r["case"] for r in rows], ["去耦合", "关反馈", "含反馈"])
        with self.assertRaises(ValueError):
            printed("jenkins_feedback", "\n".join(lines[:-1]))

    def test_nonfinite_or_missing_points_are_never_treated_as_zero(self):
        study = STUDIES["jenkins_jumps"]
        valid = (
            " width=1 hits=2 groups=3 time_error=.1 point_error=.2 before_error=.1 after_error=.2"
        )
        rows = printed(
            "jenkins_jumps",
            "\n".join(
                [f"{x}{valid}" for x in ("1e-3", "1e-4", "1e-5", "1e-6")]
                + ["1e-2 unresolved switches"]
            ),
        )
        self.assertEqual(len(figure_data(study, rows)[0]), 4)
        rows[0]["point_error"] = "nan"
        self.assertEqual(len(figure_data(study, rows)[0]), 3)
        with self.assertRaises(ValueError):
            figure_data(study, [rows[-1]])

    def test_earlier_incomplete_run_remains_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            key = ("example", "run")

            def snapshot(name, ok):
                root = Path(directory) / name
                out = root / "src/papers/example/results"
                out.mkdir(parents=True)
                (out / "first.csv").write_text("a\n1\n", encoding="utf8")
                return {"root": root, "data": {key: {"files": {"first.csv": "sha"}, "ok": ok}}}

            old = snapshot("old", False)
            new = snapshot("new", True)
            result = compare_entry(new, old, key)
            self.assertEqual(result["rows"], 1)
            self.assertFalse(result["comparable"])
            old["data"][key]["ok"] = True
            self.assertTrue(compare_entry(new, old, key)["comparable"])
            (old["root"] / "src/papers/example/results/first.csv").write_text(
                "a\n1\n2\n", encoding="utf8"
            )
            result = compare_entry(new, old, key)
            self.assertEqual(result["incompatible"], ["first.csv"])
            self.assertFalse(result["comparable"])

    def test_false_stick_is_a_warning_in_either_column(self):
        rows = [
            {"status": "false_stick"},
            {"flags": "false_stick"},
            {"status": " FALSE_STICK ", "flags": "false_stick"},
            {"status": "stick", "flags": "none"},
        ]
        self.assertEqual(dict(status_rows(rows)), {"false_stick": 3})

    def test_mixed_reports_failed_replay_at_largest_stiffness(self):
        def row(transfer, status, reaction):
            return dict(
                kn="1e8",
                transfer=transfer,
                status=status,
                reaction_N=reaction,
                field_bound_N=reaction,
            )

        mixed = row("mixed", "passed", "4.7e-12")
        replay = row("replay", "rejected", "2.26e-7")
        lower = [dict(row(t, "passed", "1e-8"), kn="1e7") for t in ("replay", "mixed")]
        note = findings("mixed", [mixed, replay, *lower], None, {})
        self.assertIn("1e+08", note)
        self.assertIn("2.26e-07", note)
        self.assertIn("rejected", note)
        self.assertIn("未同时通过", note)
        self.assertNotIn("之比", note)
        undecided = {"kn": "1e8", "status": "unresolved", "transfer": ""}
        self.assertIn("未决", findings("mixed", [undecided, *lower], None, {}))
        with self.assertRaises(ValueError):
            findings("mixed", [mixed, replay, replay], None, {})
        with self.assertRaises(ValueError):
            findings("mixed", [mixed, *lower], None, {})

    def test_flags_are_counted_once_per_row(self):
        rows = [
            {"failure": "event lost", "status": "failed", "passed": "False"},
            {"status": "repeated"},
            {"status": "unresolved"},
            {"passed": "False"},
            {"flags": "false_stick"},
            {"duplicate_of": "0"},
            {"first_failure": "limit"},
            {"flags": "none"},
        ]
        counts = status_rows(rows)
        self.assertEqual(sum(counts.values()), 7)
        self.assertEqual(counts["unresolved"], 1)
        self.assertEqual(counts["false_stick"], 1)

    def test_semantic_branch_pairing_rejects_duplicates_and_unordered_amplitudes(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            studies = {k: {"ok": True} for k in ("distributed_folds", "port_folds")}
            rows = [
                dict(
                    H=7,
                    samples=128,
                    split=1,
                    Hz=3232.45,
                    rank=i,
                    normal_um=i,
                    axial_um=0.8,
                    work_uJ=0.01,
                )
                for i in range(1, 4)
            ]
            write_rows(folder / "distributed_folds.csv", rows)

            def compare(cases):
                write_rows(folder / "port_folds.csv", cases)
                return port_check(folder, studies)

            self.assertIn("3232.45", compare(rows[::-1]))
            for changed in [dict(rank=1), dict(normal_um=0), dict(Hz=3210)]:
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    compare([*rows[:2], {**rows[-1], **changed}])
            studies["port_folds"]["ok"] = False
            self.assertEqual(port_check(folder, studies), "")

    def test_partial_grazing_points_never_count_as_a_finished_arc(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            k = "symmetry_arcs"
            file = "full_symmetry_grazing.csv"
            folder = out / k / "src/papers" / FOLDERS[k] / "results/fem"
            folder.mkdir(parents=True)
            (out / k / "stdout.log").write_text(
                "ArithmeticError: unresolved grazing point", encoding="utf8"
            )
            rec = dict(
                ok=False,
                seconds=4.2,
                revision="12345678",
                exit_code=1,
                args=plan([k])[k],
                files={file: "sha"},
            )
            study = chart_spec(k, rec)
            self.assertNotEqual(study, STUDIES[k])
            rows = [{**dict.fromkeys(study.columns.split(), i), "H": 7} for i in (1, 2)]
            write_rows(folder / file, rows)
            result = render(out, out, k, rec, 1, 1, k, k)
            self.assertTrue(result["partial"])
            self.assertFalse(result["ok"])
            self.assertEqual(result["plotted"], 2)
            self.assertIn("H7", (out / (k + ".md")).read_text(encoding="utf8"))
            self.assertIs(chart_spec(k, {**rec, "ok": True}), STUDIES[k])

    def test_winding_counts_remain_distinct_from_unresolved_observations(self):
        a = dict(
            pattern="alternating",
            H="7",
            size="8",
            p_N="0.16",
            status="unresolved",
            even="",
            odd="",
            transfer_error_um_N="5e-7",
        )
        b = dict(a, size="24", status="accepted", even="0", odd="0", transfer_error_um_N="1e-10")
        key = "projected_winding"
        svg = count_panel(key, [a, b])
        self.assertEqual(svg.count("(0, 0)"), 1)
        self.assertIn("未决", svg)
        self.assertTrue(ET.fromstring(svg).tag.endswith("svg"))
        bad = [dict(a, even="0", odd="0"), dict(b, even="-1"), dict(b, status="pending")]
        for row in bad:
            with self.subTest(row=row), self.assertRaises(ValueError):
                count_panel(key, [row])
        with self.assertRaises(ValueError):
            count_panel(key, [a, b, dict(b, pattern="both")])
        with self.assertRaises(ValueError):
            count_panel(key, [a, a])

    def test_symmetry_pattern_requires_both_solver_and_orbit_checks(self):
        cases = [
            dict(seed="small", status="both"),
            dict(seed="even", status="alternating"),
            dict(seed="both", status="LM residual 0.01 exceeds 1e-10"),
            dict(neglected_failure="No equilibrium"),
            dict(failures="mix=0.8 failed"),
        ]
        self.assertEqual(
            status_rows(cases), {"带失败信息": 2, "收敛至其他对称模式": 1, "未确认目标轨道": 1}
        )

    def test_two_extension_runs_must_match_commands_completion_and_schema(self):
        k = "symmetry_arcs"
        left = dict(args=plan([k])[k], revision="a" * 40, ok=True)
        right = dict(left, revision="b" * 40)
        a = {"fold.csv": [dict(x="1.01", phase="low")]}
        b = {"fold.csv": [dict(x="1", phase="high")]}
        result = paired(k, left, right, a, b)
        self.assertTrue(result["paired"])
        self.assertEqual((result["rows"], result["large"], result["labels"]), (1, 1, 1))
        self.assertAlmostEqual(result["worst"][0], 0.01 / 2.01)
        for receipt, change in [
            (dict(right, ok=False), b),
            (right, {"fold.csv": [dict(x="1", phase="high")] * 2}),
            (right, {"fold.csv": [dict(x="1")]}),
            (right, {**b, "arc.csv": list(b.values())[0]}),
        ]:
            result = paired(k, left, receipt, a, change)
            self.assertFalse(result["paired"])
            self.assertEqual(result["rows"], 0)
        with self.assertRaises(ValueError):
            paired(k, left, dict(right, args=["different"]), a, b)

    def test_comparison_retains_raw_warning_coordinates(self):
        data = {
            "a.csv": [{"status": "passed"}, {"status": "unresolved", "H": "15", "size": "8"}],
            "b.csv": [{"status": "failed", "failure": "lost a cycle", "hz": "3100"}],
        }
        rows = flags("period_four", dict(revision="d" * 40), data)
        self.assertEqual([(r["table"], r["row"]) for r in rows], [("a.csv", 2), ("b.csv", 1)])
        self.assertIn("H=15", rows[0]["case"])
        self.assertIn("lost a cycle", rows[1]["detail"])
