"""The editable teaching collection stays aligned with the original CLI demos."""

import io
import json
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from demo.basics.__main__ import HERE
from nhp.tools.notebooks import cases, run


class BasicTests(unittest.TestCase):
    def test_numbered_sources_match_demos(self):
        books = sorted(HERE.glob("*.ipynb"))
        scripts = []
        guide = (HERE / "README.md").read_text(encoding="utf8")
        for index, path in enumerate(books, 1):
            with self.subTest(book=path.name):
                book = json.loads(path.read_text(encoding="utf8"))
                number = f"{index:02}"
                self.assertTrue(path.name.startswith(number + "_"))
                source = book["metadata"]["nhp"]["source"]
                scripts.append(source)
                self.assertIn(f"]({path.name})", guide)
                self.assertFalse((HERE.parent / source).exists())
                intro = "".join(book["cells"][0]["source"])
                self.assertTrue(intro.startswith(f"# {number} · "))
                self.assertIn(source, intro)
                cells = [c for c in book["cells"] if c["cell_type"] == "code"]
                self.assertGreaterEqual(len(cells), 3)
                tagged = [
                    i for i, c in enumerate(cells) if "parameters" in c["metadata"].get("tags", [])
                ]
                self.assertEqual(tagged, [0])
                for cell in cells:
                    self.assertIsNone(cell["execution_count"])
                    self.assertEqual(cell["outputs"], [])
                    compile("".join(cell["source"]), str(path), "exec")
                code = "\n".join("".join(c["source"]) for c in cells)
                self.assertIn("assert", code)
                self.assertIn("Display.", code)
        self.assertEqual(len(books), 14)
        self.assertEqual(len(set(scripts)), len(books))
        self.assertEqual([p for p, _ in cases(HERE).values()], books)

    def test_benchmark_requires_a_checkout(self):
        from nhp.tools import Benchmark

        errors = io.StringIO()
        with patch.object(Benchmark, "BOOKS", {}), patch("sys.argv", ["benchmark"]):
            with redirect_stderr(errors), self.assertRaises(SystemExit) as error:
                Benchmark.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("demo/basics", errors.getvalue())

    def test_invalid_selection_starts_no_kernel(self):
        with patch("sys.argv", ["demo.basics", "03", "99"]), redirect_stderr(io.StringIO()):
            with patch("nhp.tools.notebooks.execute") as execute:
                with self.assertRaises(SystemExit) as error:
                    run(HERE, "Test")
                self.assertEqual(error.exception.code, 2)
                execute.assert_not_called()
