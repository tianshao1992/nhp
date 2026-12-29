"""Synthetic data only. Real study inputs and curves stay outside the repository."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from papers import atlas_audit as audit
from papers.atlas import html_table, link, rel
from papers.atlas_readout import point
from papers.atlas_run import MESH, digest, inventory, save


class PaperAtlasTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_empty_duplicate_or_ragged(self):
        file = self.root / "a.csv"
        for raw in ("", "x\n", "x,x\n1,2\n", "x, \n1,2\n", "x\n1,2\n", "x,y\n1\n"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                file.write_text(raw, encoding="utf8")
                audit.read_csv(file)

    def test_missing_and_nonfinite_observations(self):
        data = [dict(x="4", fd=""), dict(x="1", fd="1.125")]
        self.assertEqual(audit.metric(data, "diff", "x", "fd"), 0.125)
        self.assertEqual(audit.metric(data, "scaled", "x", "fd"), 0.0625)
        with self.assertRaisesRegex(ValueError, "No paired"):
            audit.metric(data[:1], "diff", "x", "fd")
        for entry in ("inf", "-INF", "NaN"):
            with self.assertRaises(ValueError):
                audit.number(entry)
            file = self.root / "x.csv"
            file.write_text(f"x\n{entry}\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                audit.compare_tables(file, file)

    def test_comparison_checks_dimensions_and_tracks_text(self):
        first, second = self.root / "a.csv", self.root / "b.csv"
        first.write_text("force,status\n4,done\n", encoding="utf8")
        for raw in ("status,force\ndone,4\n", "force,status\n4,done\n5,other\n"):
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                second.write_text(raw, encoding="utf8")
                audit.compare_tables(first, second)
        second.write_text("force,status\n5,fail\n", encoding="utf8")
        worst, large, labels, events, count = audit.compare_tables(first, second)
        self.assertAlmostEqual(worst[0], 1 / 6)
        self.assertEqual(worst[1:], (1, "force", "4", "5"))
        self.assertEqual((large, labels, count), (1, 1, 1))
        self.assertEqual(events, [[first.name, 1, "status", "done", "fail"]])

    def test_peak_check_is_recomputed(self):
        row = dict(
            selected="True",
            within_tolerance="True",
            paper_omega="4",
            omega="4.12",
            paper_amplitude="2",
            amplitude="2.3",
            delta_omega="0.12",
            delta_amplitude="0.3",
            omega_read_tolerance="0.14",
            amplitude_read_tolerance="0.35",
        )
        keys = ("within", "selected", "within_tolerance")
        self.assertEqual(audit.metric([row], *keys), "1 / 1")
        for field, val in [
            ("omega", "3"),
            ("within_tolerance", "False"),
            ("selected", "False"),
            ("delta_amplitude", "0"),
            ("amplitude_read_tolerance", "0.1"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit.metric([row | {field: val}], *keys)

    def test_point_selection_does_not_guess(self):
        rows = [dict(hz="10", law="slip"), dict(hz="10", law="open")]
        self.assertEqual(point(rows, hz=10, law="open"), rows[1])
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            point(rows, hz=10)
        with self.assertRaisesRegex(ValueError, "Missing"):
            point(rows, hz=12)

    def test_links_and_cells(self):
        text = link(rel(self.root, self.root / "a b/c+d.csv"), "<curve>")
        self.assertIn('href="a%20b/c%2Bd.csv"', text)
        self.assertIn("&lt;curve&gt;", text)
        self.assertIn("&lt;1", html_table(["A&B"], [["<1"]]))
        self.assertIn("A&amp;B", html_table(["A&B"], []))

    def catalog(self):
        src = self.root / "src"
        base = src / "papers/2019_fixture"
        base.mkdir(parents=True)
        (base / "run.py").write_text("pass", encoding="utf8")
        catalog = base.parent / "catalog.csv"
        with catalog.open("w", encoding="utf8", newline="") as file:
            csv.writer(file).writerows([["folder", "kind"], ["2019_fixture", "方法"]])
        return src, catalog

    def test_catalog_rejects_duplicates_and_unlisted_cases(self):
        src, file = self.catalog()
        self.assertEqual(len(inventory(src)), 1)
        with file.open("a", encoding="utf8") as handle:
            handle.write("2019_fixture,方法\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            inventory(src)
        file.write_text("folder,kind\n2019_fixture,方法\n", encoding="utf8")
        (src / "papers/2001_other").mkdir()
        with self.assertRaisesRegex(ValueError, "directories differ"):
            inventory(src)

    def test_failure_kept_and_receipts_bound_to_run(self):
        src, _ = self.catalog()
        mesh = src / MESH
        mesh.parent.mkdir(parents=True)
        mesh.write_text("synthetic", encoding="utf8")
        sources = {p.relative_to(src).as_posix(): digest(p) for p in src.rglob("*") if p.is_file()}
        name, mode, args = inventory(src)[0]
        revision = "c" * 40
        key = f"{name}.{mode}"
        logs = self.root / "logs"
        logs.mkdir()
        log = logs / f"{key}.log"
        log.write_text("deliberate failure", encoding="utf8")
        save(self.root / "plan.json", dict(revision=revision, sources=sources, plan=inventory(src)))
        save(self.root / "platform.json", dict(threads=[["blas", 1]], cuda_visible="-1"))
        receipt = dict(
            revision=revision,
            case=name,
            mode=mode,
            args=args,
            log_sha256=digest(log),
            seconds=1,
            exit_code=1,
            files={},
            utc="2026-01-01T00:00:00+00:00",
            finished="2026-01-01T00:00:01+00:00",
        )
        save(logs / f"{key}.json", receipt)
        status = dict(revision=revision, count=1, errors=[key])
        save(self.root / "status.json", status)
        with (
            patch.object(audit, "PIN", digest(mesh)),
            patch.object(audit, "RUN", {name: None}),
            patch.object(audit, "FEM", {}),
        ):
            self.assertFalse(audit.verify(self.root)["data"][name, mode]["ok"])
            save(self.root / "status.json", status | dict(errors=[]))
            with self.assertRaisesRegex(ValueError, "Completion"):
                audit.verify(self.root)
            save(self.root / "status.json", status)
            save(logs / f"{key}.json", receipt | dict(revision="d" * 40))
            with self.assertRaisesRegex(ValueError, "Receipt"):
                audit.verify(self.root)
            save(logs / f"{key}.json", receipt)
            foreign = src / "papers/2019_fixture/saved.csv"
            foreign.write_text("external", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Untracked"):
                audit.verify(self.root)
            foreign.unlink()
            output = foreign.parent / "results"
            output.mkdir()
            (output / "saved.csv").write_text("external", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Outputs changed"):
                audit.verify(self.root)
            log.write_text("modified", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Receipt"):
                audit.verify(self.root)
