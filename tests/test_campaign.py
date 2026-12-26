"""Offline checks for the single-stage handoff. No devices or downloads."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from research.sparse_solvers import campaign


class CampaignTests(unittest.TestCase):
    def test_preview_is_offline_and_never_chains_stages(self):
        self.assertEqual(campaign.PLAN.keys(), campaign.EXPECTED.keys())
        with (
            patch("sys.argv", ["campaign"]),
            patch.object(campaign, "execute", side_effect=AssertionError),
            patch.object(campaign, "probe", side_effect=AssertionError),
            redirect_stdout(io.StringIO()) as log,
        ):
            campaign.main()
        self.assertEqual(len(log.getvalue().splitlines()), len(campaign.PLAN))
        for forbidden in ("--download", "--direct", "--basis", "--shift"):
            self.assertNotIn(forbidden, log.getvalue())

    def test_dirty_or_mismatched_revision_is_refused(self):
        sha = "b" * 40
        for replies in ([sha, " M README.md"], ["c" * 40]):
            with (
                patch("subprocess.check_output", side_effect=replies),
                self.assertRaisesRegex(RuntimeError, "clean checkout"),
            ):
                campaign.check_revision(sha)

    def test_large_stage_rejects_low_or_unknown_free_memory(self):
        with (
            patch.object(campaign, "check_revision"),
            patch("subprocess.run", side_effect=AssertionError),
            patch("subprocess.check_output", return_value='{"free_gib": 16}'),
        ):
            for ram in (None, 96):
                with patch.object(campaign, "available_ram", return_value=ram):
                    with self.assertRaisesRegex(RuntimeError, "VRAM"):
                        campaign.execute("scalar", "a" * 40)

    def test_completion_and_two_residuals_checked_after_warmup(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            child = root / "case"
            child.mkdir()
            manifest = child / "run.json"
            manifest.write_text(json.dumps({"git": "abc"}))
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                campaign.check_results(root, "abc", "thermal")
            manifest.write_text(json.dumps({"git": "abc", "finished": "done"}))
            (child / "trace.csv").write_text("step,recursive\n1,0\n")
            data = child / "diagnostic.csv"
            head = "trial,passed,residual,scaled_residual\n0,False,1,1\n"
            data.write_text(head)
            with self.assertRaisesRegex(RuntimeError, "measured rows"):
                campaign.check_results(root, "abc", "thermal")
            for line, misses in (("True,1e-9,0", 0), ("True,0,1e-4", 1), ("False,0,0", 1)):
                data.write_text(head + "1," + line)
                self.assertEqual(campaign.check_results(root, "abc", "thermal")["misses"], misses)
