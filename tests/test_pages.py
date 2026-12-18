"""Offline guide navigation, native equations, local plots and protected readers."""

import shutil
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from docs.build_pages import build


class PageTests(unittest.TestCase):
    def test_protect_existing_html(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "README.md").write_text("New")
            page = root / "README.html"
            page.write_text("Independent")
            with self.assertRaises(FileExistsError):
                build(root)
            self.assertEqual(page.read_text(), "Independent")

    @unittest.skipUnless(shutil.which("pandoc") or find_spec("pypandoc"), "requires Pandoc")
    def test_links_math_and_exclusions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "demo"
            (directory / "results").mkdir(parents=True)
            (root / "CHANGELOG.md").write_text("# Updates\n\n[home](README.md)")
            (directory / "results" / "raw.md").write_text("omit")
            reference = directory / "results/reference"
            reference.mkdir()
            (reference / "README.md").write_text("# Reference guide")
            (directory / "README.md").write_text("# Test\n\n[home](../README.md)")
            (directory / "run.md").write_text("# Run\n\n![x](figure.png)")
            (root / "README.md").write_text(
                "# Title\n\n[docs](demo/) [run](demo/run.md#run) "
                "[source](https://example.org/file.md) $u^2$"
            )
            pages = build(root)
            self.assertEqual(len(pages), 5)
            self.assertTrue((reference / "README.html").is_file())
            changes = (root / "CHANGELOG.html").read_text(encoding="utf8")
            self.assertIn('href="README.html"', changes)
            self.assertIn('href="CHANGELOG.md"', changes)
            self.assertFalse((directory / "results" / "raw.html").exists())
            main = (root / "README.html").read_text(encoding="utf8")
            self.assertIn('href="CHANGELOG.html"', main)
            self.assertIn('href="demo/README.html"', main)
            self.assertIn('href="demo/run.html#run"', main)
            self.assertIn('href="https://example.org/file.md"', main)
            self.assertIn("<math ", main)
            self.assertNotIn("<script", main)
            self.assertNotIn("tutorials/index.html", main)
            self.assertIn('src="figure.png"', (directory / "run.html").read_text(encoding="utf8"))
            build(root)
            self.assertEqual(main, (root / "README.html").read_text(encoding="utf8"))

            for name in ("tutorials", "basics"):
                self.check_local_book(root, directory, name)

    def check_local_book(self, root, directory, name):
        lesson = directory / name
        lesson.mkdir()
        (lesson / "01.ipynb").touch()
        (lesson / "README.md").write_text("[demo](01.ipynb)")
        target = directory / "results" / name / "01.html"
        target.parent.mkdir()
        target.touch()
        build(root)
        self.assertIn(
            f'href="../results/{name}/01.html"',
            (lesson / "README.html").read_text(encoding="utf8"),
        )
