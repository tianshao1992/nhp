"""Tutorial sources, numerical examples and offline plots."""

import io
import json
import re
import shutil
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from demo.tutorials.__main__ import HERE
from nhp.tools.notebooks import execute

BOOKS = sorted(HERE.glob("*.ipynb"))
NOTEBOOKS = ("nbclient", "nbformat", "ipykernel", "matplotlib")


class TutorialTests(unittest.TestCase):
    def test_indexed_sources_and_links(self):
        self.assertEqual([book.name[:2] for book in BOOKS], ["01", "02", "03", "04"])
        for folder in (HERE, HERE.parent):
            index = (folder / "README.md").read_text(encoding="utf-8")
            for link in re.findall(r"\]\(([^)]+)\)", index):
                if "://" not in link:
                    self.assertTrue((folder / link).is_file(), link)
        index = (HERE / "README.md").read_text(encoding="utf-8")
        for book in BOOKS:
            self.assertIn(f"]({book.name})", index)
            cells = json.loads(book.read_text(encoding="utf-8"))["cells"]
            self.assertEqual(cells[0]["cell_type"], "markdown")
            for cell in cells:
                if cell["cell_type"] == "code":
                    self.assertEqual(cell["outputs"], [])
                    self.assertIsNone(cell["execution_count"])
                    compile("".join(cell["source"]), str(book), "exec")

    @unittest.skipUnless(find_spec("matplotlib"), "install .[notebooks] for tutorial plots")
    def test_examples_check_their_results_and_plot(self):
        import matplotlib.pyplot as plt

        for book in BOOKS:
            with self.subTest(book=book.name), patch.object(plt, "show") as show:
                scope = {}
                cells = json.loads(book.read_text(encoding="utf-8"))["cells"]
                try:
                    with redirect_stdout(io.StringIO()):
                        for cell in cells:
                            if cell["cell_type"] == "code":
                                exec(compile("".join(cell["source"]), str(book), "exec"), scope)
                    show.assert_called()
                    self.assertTrue(plt.get_fignums())
                finally:
                    plt.close("all")

    @unittest.skipUnless(
        all(map(find_spec, NOTEBOOKS)) and (shutil.which("pandoc") or find_spec("pypandoc")),
        "install .[notebooks] to execute",
    )
    def test_run_and_export_preserves_source(self):
        source = HERE / "01_cubic.ipynb"
        original = source.read_bytes()
        with TemporaryDirectory() as folder:
            output = Path(folder)
            execute(source, output)
            self.assertEqual(source.read_bytes(), original)
            book = json.loads((output / source.name).read_text(encoding="utf-8"))
            cells = [cell for cell in book["cells"] if cell["cell_type"] == "code"]
            self.assertTrue(all(cell["execution_count"] for cell in cells))
            self.assertTrue((output / "01_cubic_1.png").read_bytes().startswith(b"\x89PNG"))
            html = (output / "01_cubic.html").read_text(encoding="utf-8")
            self.assertIn('src="data:image/png;base64,', html)
            self.assertIn('<math display="block"', html)
            self.assertNotIn("<script", html)
