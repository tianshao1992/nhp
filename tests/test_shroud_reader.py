"""The shroud reader uses the independent study directories, never the original figure counts."""

import csv
import unittest
from base64 import b64decode
from pathlib import Path

from examples.shroud.report import ROOT, STUDIES, render


class ReaderTests(unittest.TestCase):
    def test_papers_and_commands(self):
        with (ROOT / "catalog.csv").open(encoding="utf-8-sig") as stream:
            catalog = {r["folder"] for r in csv.DictReader(stream)}
        self.assertEqual(len({s.folder for s in STUDIES}), len(STUDIES))
        for study in STUDIES:
            with self.subTest(folder=study.folder):
                self.assertIn(study.folder, catalog)
                self.assertTrue(all(study.notes()))
                script = ROOT.parent.joinpath(*study.module.split(".")).with_suffix(".py")
                self.assertTrue(script.is_file(), script)
                paper = (ROOT / study.folder / "README.md").read_text(encoding="utf8")
                self.assertIn(f"python -m {study.module}", paper)

    def test_embedded_figures(self):
        # A fresh clone has no third-party mesh or generated outputs.
        if not all((ROOT / s.folder / "results/shroud").is_dir() for s in STUDIES):
            self.skipTest("Generate the independent studies with python -m examples.shroud")
        html = render()
        self.assertNotIn("{{", html)
        images = html.split('src="data:image/png;base64,')[1:]
        files = [
            ROOT / s.folder / "results/shroud" / (name + ".png")
            for s in STUDIES
            for name in s.figures.split()
        ]
        self.assertEqual(len(files), len(images))
        for data, file in zip(images, files):
            self.assertEqual(
                b64decode(data.split('"', 1)[0], validate=True), Path(file).read_bytes()
            )
