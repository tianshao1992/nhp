"""更新日志的结构及 Git 覆盖 / No dependency on the developer's branch or network."""

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from docs.changelog import COMMITS, ROOT, check, records


class ChangeLogTests(unittest.TestCase):
    def test_export_is_utf8_and_works_without_git(self):
        data = subprocess.check_output([sys.executable, "-m", "docs.changelog", "--json"], cwd=ROOT)
        entries = json.loads(data.decode("utf8"))
        self.assertEqual(entries, list(records((ROOT / "CHANGELOG.md").read_text(encoding="utf8"))))
        self.assertTrue(all(row["impact"] and row["verification"] for row in entries))

    def test_duplicate_and_mismatched_links(self):
        header = "## 2026-12-18 · 接触\n\n**影响** 导入\n\n**复核** 试算\n\n"
        item = f"- [aaaaaaa]({COMMITS}{'a' * 40}) 修正路径\n"
        for broken in (item + item, item.replace("[aaaaaaa]", "[baaaaaa]"), ""):
            with self.assertRaises(ValueError):
                list(records(header + broken))

    @unittest.skipUnless(shutil.which("git"), "requires Git")
    def test_only_log_maintenance_is_exempt(self):
        with TemporaryDirectory() as tmp:

            def git(*args):
                return subprocess.check_output(["git", *args], cwd=tmp, encoding="utf8").strip()

            def commit(file):
                Path(tmp, file).write_text("# Test\n")
                git("add", "--", file)
                git(
                    "-c",
                    "user.name=Test",
                    "-c",
                    "user.email=test@example.invalid",
                    "commit",
                    "--no-gpg-sign",
                    "-qm",
                    file,
                )

            git("init", "-q")
            commit("model.py")
            sha, day = git("log", "-1", "--format=%H %as").split()
            entry = dict(commit=sha, date=day)
            self.assertIn(sha, check([], tmp)[0])
            self.assertTrue(check([dict(entry, date="2000-01-01")], tmp))
            commit("CHANGELOG.md")
            self.assertEqual(check([entry], tmp), [])
            commit("README.md")
            self.assertIn("README.md", check([entry], tmp)[0])
