"""DGEN fan, including a synthetic shift independent of the measured data."""

import unittest
from importlib.util import find_spec

import numpy as np

from research.mistuning import dgen380 as fan
from research.mistuning import so3


class FanTest(unittest.TestCase):
    def test_lag_and_independent_alignment(self):
        t = np.arange(210)
        profile = np.arange(14) ** 2
        a = np.tile(profile, 15)
        b = np.tile(np.roll(profile, 5), 15)
        self.assertEqual(fan.mismatch(a).argmin() + 1, 14)
        k, phase = fan.align((t + 0.25, a), (t, b))
        self.assertEqual(k, 5)
        np.testing.assert_allclose(phase, 360 * 4.75 / 14)
        b[98:] = np.roll(b[98:], 1)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            fan.align((t + 0.25, a), (t, b))
        with self.assertRaisesRegex(ValueError, "matching counts"):
            fan.align((t[:-1], a[:-1]), (t, b))
        with self.assertRaisesRegex(ValueError, "variation"):
            fan.mismatch(np.ones(210))

    @unittest.skipUnless(
        so3.ARCHIVE.is_file() and find_spec("nptdms"), "Optional archive and npTDMS required"
    )
    def test_tdms_optical_signatures(self):
        events = []
        for i, y in enumerate(fan.read()):
            t, v = fan.passages(y, 0.04 if i % 2 == 0 else 0.2)
            self.assertEqual(len(t), 219)
            self.assertEqual(fan.mismatch(v).argmin() + 1, 14)
            self.assertEqual(fan.mismatch(np.diff(t)).argmin() + 1, 1)
            events.append((t, v))
        for i, value in enumerate([-82.45153, -82.46968]):
            shift, phase = fan.align(events[i], events[i + 2])
            self.assertEqual(shift, 11)
            self.assertAlmostEqual(np.median(phase), value, places=4)
