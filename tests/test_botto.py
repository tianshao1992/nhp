"""Known decay, extra trigger, short-window failures and optional 74 measured traces."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from research.mistuning import botto


def synthetic(mode):
    """An exact damped sinusoid and a second burst well after the decay of interest."""
    hz = (520.0, 1355.0)[mode - 1]
    loss = 0.003
    start = 20047
    t = (np.arange(125000) - start) / botto.FS
    decay = np.exp(-np.pi * hz * loss * np.maximum(t, -0.05)) * np.cos(2 * np.pi * hz * t + 0.3)
    current = np.zeros_like(t)
    current[:start] = np.cos(2 * np.pi * hz * t[:start])
    current[96000:97000] = np.cos(2 * np.pi * hz * t[96000:97000])
    raw = decay.copy()
    raw[96000:97000] += 4 * current[96000:97000]
    return hz, loss, start, raw, decay[start : start + 22000], current


class DovetailDecayTest(unittest.TestCase):
    def test_switch_does_not_identify_primary_decay(self):
        for mode in (1, 2):
            _, _, k, raw, y, c = synthetic(mode)
            switch = botto._last_switch(c)
            self.assertEqual(switch, 97000)
            self.assertIsNone(botto._last_switch(c[:0]))
            _, wrong = botto.register(raw, y, mode, method="switch", switch=switch)
            self.assertGreater(wrong, 0.9)
            for method in ("full", "fast"):
                pos, error = botto.register(raw, y, mode, method=method)
                self.assertEqual(pos, k)
                self.assertLess(error, 1e-6)

    def test_known_frequency_and_loss(self):
        for mode in (1, 2):
            hz, loss, k, raw, y, _ = synthetic(mode)
            t, est = botto.estimate(raw, k, len(y), mode)
            self.assertEqual(t.shape, (21,))
            self.assertEqual(est.shape, (4, 21, 2))
            np.testing.assert_allclose(est[:, :, 0], hz, atol=0.006)
            np.testing.assert_allclose(est[:, :, 1], loss, atol=2e-5)

    def test_revert_on_bad_coarse_lag(self):
        _, _, k, raw, y, _ = synthetic(1)
        # A false initial candidate forces the full-record search.
        original = botto._match

        def false_lag(z, v):
            return (9000, 0.7) if len(z) == 12500 else original(z, v)

        with patch.object(botto, "_match", side_effect=false_lag) as matched:
            self.assertEqual(botto.register(raw, y, 1)[0], k)
            self.assertEqual(matched.call_count, 3)

    def test_missing_or_short_records(self):
        _, _, k, raw, y, _ = synthetic(1)
        with self.assertRaisesRegex(ValueError, "shaker"):
            botto.register(raw, y, 1, method="switch")
        for bad in (np.zeros_like(y), np.full_like(y, np.nan), y[:300]):
            with self.assertRaises(ValueError):
                botto.register(raw, bad, 1)
        with self.assertRaisesRegex(ValueError, "Cycle window"):
            botto.estimate(raw, k, 4000, 1)
        with self.assertRaisesRegex(ValueError, "signal"):
            botto.estimate(np.zeros_like(raw), k, len(y), 1)

    @unittest.skipUnless(
        botto.ARCHIVE.is_file() and find_spec("h5py"), "Optional 2.43 GB archive and h5py required"
    )
    def test_original_archive(self):
        counts = [0, 0]
        missed = []
        for row in botto.trials():
            counts[row.mode - 1] += 1
            k, e = botto.register(row.raw, row.template, row.mode)
            self.assertLess(e, 0.05)
            if row.switch is None:
                missed.append((row.mode, row.number))
            elif row.mode == 2 and row.number in (4, 49):
                self.assertEqual(k, {4: 863745, 49: 846153}[row.number])
                self.assertGreater(row.switch - k, 4 * botto.FS)
                self.assertEqual(botto.register(row.raw, row.template, 2, method="full")[0], k)
        self.assertEqual(counts, [15, 59])
        self.assertEqual(missed, [(1, j) for j in range(10, 15)])
