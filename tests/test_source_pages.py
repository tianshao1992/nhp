"""Page selection from synthetic metadata. No paper PDF or Poppler required."""

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from papers import source_pages


def jpeg(n):
    # Marker-only stub. Production rendering and decoding are tested separately.
    return b"\xff\xd8" + str(n).encode() + b"\xff\xd9"


class SourcePageTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.paper = self.root / "control"
        self.paper.mkdir()
        self.out = self.paper / "results/fem/source"
        self.table = self.paper / "comparison.csv"
        self.table.write_text("page\n2 4\n3\n4\n", encoding="utf-8-sig")
        root = patch.object(source_pages, "ROOT", self.root)
        root.start()
        self.addCleanup(root.stop)
        self.pdf = self.root / "test sheet.pdf"

    @patch.object(subprocess, "check_output")
    def test_distinct_order_and_untouched_local_images(self, render):
        self.out.mkdir(parents=True)
        (self.out / "1.jpg").write_bytes(b"other")
        render.side_effect = [jpeg(i) for i in (2, 3, 4)]
        self.assertEqual(source_pages.extract("control", self.pdf), 3)
        self.assertEqual(render.call_count, 3)
        for number, call in enumerate(render.call_args_list, 2):
            command = call.args[0]
            self.assertEqual(command[-1], str(self.pdf))
            for flag in ("-f", "-l"):
                self.assertEqual(command[command.index(flag) + 1], str(number))
            self.assertEqual((self.out / f"{number}.jpg").read_bytes(), jpeg(number))
        self.assertEqual((self.out / "1.jpg").read_bytes(), b"other")

    @patch.object(subprocess, "check_output")
    def test_last_page_failure_preserves_previous_set(self, render):
        self.out.mkdir(parents=True)
        old = self.out / "2.jpg"
        old.write_bytes(b"previous")
        render.side_effect = [jpeg(2), jpeg(3), subprocess.CalledProcessError(99, "pdftoppm")]
        with self.assertRaisesRegex(ValueError, "page 4.*exit 99"):
            source_pages.extract("control", self.pdf)
        self.assertEqual(list(self.out.iterdir()), [old])
        self.assertEqual(old.read_bytes(), b"previous")

    @patch.object(subprocess, "check_output")
    def test_truncated_or_missing_image_leaves_no_new_files(self, render):
        for tail in (b"", b"\xff\xd8partial", b"missing start\xff\xd9"):
            render.side_effect = [jpeg(2), tail]
            with self.assertRaisesRegex(ValueError, "page 3"):
                source_pages.extract("control", self.pdf)
            self.assertFalse(self.out.exists())

    @patch.object(subprocess, "check_output")
    def test_reject_nonpositive_numbers_before_calling_renderer(self, render):
        for invalid in (-1, 0):
            self.table.write_text(f"page\n2 {invalid}\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "positive"):
                source_pages.extract("control", self.pdf)
        render.assert_not_called()
