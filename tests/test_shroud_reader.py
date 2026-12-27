"""The shroud reader uses the independent study directories, never the original figure counts."""

import csv
import unittest
from base64 import b64decode
from pathlib import Path

from papers.comparison import ROOT, STUDIES, comparisons, render


class ReaderTests(unittest.TestCase):
    def test_public_reader_has_no_dangling_code_anchors(self):
        html = (ROOT / "index.html").read_text(encoding="utf8")
        self.assertNotIn('href="#cb', html)
        self.assertEqual(html.count('data-fem="1"'), len(STUDIES))

    def test_papers_and_commands(self):
        with (ROOT / "catalog.csv").open(encoding="utf-8-sig") as stream:
            catalog = {r["folder"] for r in csv.DictReader(stream)}
        self.assertEqual(len({s.folder for s in STUDIES}), len(STUDIES))
        self.assertEqual({s.folder for s in STUDIES}, catalog - {"2022_cubic_isola"})
        for study in STUDIES:
            with self.subTest(folder=study.folder):
                self.assertIn(study.folder, catalog)
                self.assertTrue(all(study.notes()))
                script = ROOT.parent.joinpath(*study.module.split(".")).with_suffix(".py")
                self.assertTrue(script.is_file(), script)
                paper = (ROOT / study.folder / "README.md").read_text(encoding="utf8")
                self.assertIn(f"python -m {study.module}", paper)

    def test_independent_entry_points_and_figure_references(self):
        entries = {path.parent.name for path in ROOT.glob("20*/fem.py")}
        self.assertEqual(entries, {study.folder for study in STUDIES})
        for study in STUDIES:
            with self.subTest(folder=study.folder):
                self.assertEqual(study.module, f"papers.{study.folder}.fem")
                rows = comparisons(study.folder)
                self.assertEqual({r["image"] for r in rows}, set(study.figures.split()))
                for row in rows:
                    for field in ("figure", "observable", "comparison", "limit"):
                        self.assertTrue(row[field].strip())
                    if row["figure"] != "独立检验":
                        self.assertTrue(row["page"], row["figure"])
                    self.assertTrue(all(int(n) > 0 for n in row["page"].split()))

    def test_embedded_figures(self):
        # A fresh clone has no third-party mesh or generated outputs.
        if not all((ROOT / s.folder / "results/fem").is_dir() for s in STUDIES):
            self.skipTest("Generate the independent studies with python -m papers.fem")
        html = render()
        self.assertNotIn("{{", html)
        self.assertEqual(
            html.count('class="note"'), sum(len(comparisons(s.folder)) for s in STUDIES)
        )
        self.assertNotIn("data:image/jpeg", html)
        self.assertNotIn("friction_peaks.csv", render([STUDIES[3]]))
        self.assertNotIn("{{", render(STUDIES[-2:]))
        images = html.split('src="data:image/png;base64,')[1:]
        files = [
            ROOT / s.folder / "results/fem" / (name + ".png")
            for s in STUDIES
            for name in s.figures.split()
        ]
        self.assertEqual(len(files), len(images))
        for data, file in zip(images, files):
            self.assertEqual(
                b64decode(data.split('"', 1)[0], validate=True), Path(file).read_bytes()
            )
