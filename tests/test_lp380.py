"""Offline LP steam stage tests, including a pinned optional journal PDF."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from research.mistuning import lp380


class SteamStageTest(unittest.TestCase):
    def test_check_digest_first(self):
        with patch("pathlib.Path.read_bytes", return_value=b"not the journal PDF"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                lp380.read()

    def test_complete_series_required(self):
        stream = b"".join(f"{i} 9 1 -6 re\n".encode() for i in range(53))
        np.testing.assert_array_equal(next(lp380._bars(stream)), np.full(53, 6))
        for bad in (stream[:-12], stream.replace(b"9 1 -6", b"8 1 -6", 1)):
            with self.assertRaises(ValueError):
                list(lp380._bars(bad))

    def test_orientation_and_phase(self):
        x = np.array([1, 0, 3, 7, 4, 1, -3])
        for direction in (1, -1):
            other = 2 * x[(3 + direction * np.arange(len(x))) % len(x)] + 1
            scores = lp380.registration(x, other)
            expected = (int(direction < 0), (-direction * 3) % len(x))
            self.assertEqual(np.unravel_index(scores.argmax(), scores.shape), expected)
            self.assertAlmostEqual(scores[expected], 1)
        with self.assertRaisesRegex(ValueError, "Constant"):
            lp380.registration(x, np.ones_like(x))

    def test_withhold_both_pressures(self):
        repeated = np.array([[[1, 3], [0, 2]], [[1, 3], [0, 2]]])
        np.testing.assert_allclose(lp380.holdout(repeated), [1, 0])
        permuted = repeated.copy()
        permuted[1] = permuted[1, :, ::-1]
        np.testing.assert_allclose(lp380.holdout(permuted), [1, 2])
        with self.assertRaisesRegex(ValueError, "two runs"):
            lp380.holdout(repeated[:1])

    @unittest.skipUnless(
        lp380.PDF.is_file() and find_spec("pypdf"), "Optional PDF and pypdf required"
    )
    def test_all_twenty_figures(self):
        f = lp380.read()
        self.assertEqual(set(f), set(range(4, 24)))
        self.assertEqual(sum(rows.size for rows in f.values()), 2279)
        # Independently scaled repeated bar sets, from separate charts.
        np.testing.assert_allclose(f[12][0], f[4][0], atol=0.001)
        np.testing.assert_allclose(f[12][1], f[5][0], atol=0.0005)
        np.testing.assert_allclose(f[8][1], f[9][0], atol=0.0003)
        np.testing.assert_allclose(f[10][1], f[11][0], atol=0.0023)
        score = lp380.registration(f[7][0], f[8][0])
        self.assertEqual(np.unravel_index(score.argmax(), score.shape), (1, 51))
        self.assertLess(score[0, 0], -0.7)
        self.assertGreater(score.max(), 0.998)
        self.assertGreater(lp380.registration(f[6][0], f[10][1])[1, 51], 0.919)
        amp, freq = (np.stack([f[i] for i in range(n, n + 3)]) for n in (12, 16))
        self.assertTrue(np.all(amp[:, 0] > amp[:, 1]))
        np.testing.assert_array_equal(freq.argmax(axis=2), np.full((3, 2), 29))
        np.testing.assert_allclose(lp380.holdout(amp), [0.192042, 0.195208], atol=1e-6)
        np.testing.assert_allclose(lp380.holdout(freq), [0.020815, 0.010821], atol=1e-6)
        single, multi = f[23].mean(axis=1)
        self.assertAlmostEqual(single / multi, 1.24256, places=5)
