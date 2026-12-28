"""离线合成回归与可选实测验证 / No network calls or writes."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.mistuning import wheel


class WheelTest(unittest.TestCase):
    def test_frequency_table(self):
        rows = [f";Blade {i};1;2;3;4;5;6;7" for i in range(1, 14)]
        data = "\n".join(rows).encode()
        np.testing.assert_array_equal(wheel._table(data), np.tile(np.arange(1, 8), (13, 1)))
        for broken in (
            data.split(b"\n", 1)[1],
            data.replace(b"Blade 2;", b"Blade 1;"),
            data.replace(b";3;", b";nan;"),
            data.replace(b";4;", b";5;"),
        ):
            with self.assertRaises(ValueError):
                wheel._table(broken)

    def test_bad_cache_is_preserved(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / wheel.TABLES[0]
            path.write_bytes(b"malformed file")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                wheel.download(tmp)
            self.assertEqual(path.read_bytes(), b"malformed file")

    def test_five_impacts(self):
        frequencies = np.array([4100, 6900, 8450, 10600, 12000, 15000, 16200])
        t = np.arange(10240) / 51200
        laser = np.tile(np.sin(2 * np.pi * frequencies[:, None] * t).sum(0), 5)
        hammer = np.zeros_like(laser)
        hammer[100::10240] = 2.0
        for tail in (1.0, 0.01):
            np.testing.assert_array_equal(wheel.peaks(laser, hammer, tail=tail), frequencies)
        with self.assertRaises(ValueError):
            wheel.peaks(laser, hammer, tail=0)
        with self.assertRaisesRegex(ValueError, "five"):
            wheel.peaks(laser[:-1], hammer[:-1])

    @unittest.skipUnless(
        all((wheel.DATA / name).is_file() for name in wheel.TABLES),
        "Optional wheel tables not cached",
    )
    def test_measured_scatter(self):
        machine, manual = wheel.read()
        np.testing.assert_array_equal(machine[:, 0], manual[:, 0])
        self.assertAlmostEqual(machine[:, 0].mean(), 4091.923076923)
        self.assertAlmostEqual(machine[:, 6].std(), 54.087, places=3)
        self.assertAlmostEqual(abs(machine[:, 5] - manual[:, 5]).mean(), 153.846, places=3)

    @unittest.skipUnless(
        (wheel.DATA / wheel.RAW[0]).is_file(), "Optional impact archive not cached"
    )
    def test_measured_impact(self):
        channels = wheel._channels(wheel.DATA / wheel.RAW[0])
        np.testing.assert_array_equal(
            wheel.peaks(*channels), [4075, 6825, 8390, 10700, 11995, 14765, 16300]
        )
        np.testing.assert_array_equal(
            wheel.peaks(*channels, tail=1.0), [4075, 6795, 8390, 10705, 11995, 15310, 16715]
        )
