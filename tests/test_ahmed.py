"""独立叶冠台架 / Offline checks plus optional full thesis extraction."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from research.mistuning import ahmed


class ShroudBenchTest(unittest.TestCase):
    def test_verify_before_reading(self):
        with patch("pathlib.Path.read_bytes", return_value=b"changed PDF"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ahmed.read()

    def test_noninteger_samples_and_actual_holdout(self):
        n = 190
        hz = 310
        phase = np.arange(n) * 2 * np.pi * hz / ahmed.FS
        force = np.column_stack((np.cos(phase), 2 * np.sin(phase), 30 + 3 * np.cos(3 * phase)))
        self.assertGreater(ahmed.harmonic_error(force, hz, 1), 0.6)
        self.assertLess(ahmed.harmonic_error(force, hz, 3), 1e-12)
        # A bias confined to the test cycle must not shift the fitted DC.
        length = int(np.ceil(ahmed.FS / hz))
        force[-length:, 2] += 5
        ac = force[-length:] - force[-length:].mean(axis=0)
        self.assertAlmostEqual(
            ahmed.harmonic_error(force, hz, 3), 5 * np.sqrt(length) / np.linalg.norm(ac)
        )

    def test_invalid_sampling(self):
        for f, hz, h in (
            (np.ones((190, 2)), 310, 1),
            (np.ones((40, 3)), 310, 1),
            (np.ones((190, 3)), 310, 1),
            (np.full((190, 3), np.nan), 310, 1),
            (np.ones((190, 3)), 310, 0),
            (np.ones((190, 3)), 320, 30),
        ):
            with self.assertRaises(ValueError):
                ahmed.harmonic_error(f, hz, h)

    def test_leave_entire_preload_case_out(self):
        n = np.repeat(np.array([[30.0], [40.0], [54.0]]), 18, axis=1)
        x = np.sort((n[:, 0:1] / ahmed.DRIVE).ravel())
        table = np.column_stack([x, 2 * x, 300 + 0.1 * x])
        np.testing.assert_allclose(ahmed.preload_error(table, n), 0, atol=1e-12)
        table[-2, 1] += 10
        self.assertGreater(ahmed.preload_error(table, n)[0, 1], 2)

    @unittest.skipUnless(
        ahmed.PDF.is_file() and find_spec("pypdf"), "Optional thesis and pypdf required"
    )
    def test_three_cases_and_both_sweeps(self):
        peaks, normal, sweeps, waves = ahmed.read()
        self.assertEqual(normal.shape, (2, 3, 18))
        self.assertEqual(sweeps.shape, (2, 2, 61))
        self.assertEqual(sum(len(f) for pair in waves.values() for f in pair), 4529)
        self.assertTrue(np.all(np.diff(peaks[:, 1]) > 0))
        self.assertTrue(np.all(np.diff(peaks[:, 2]) >= 0))
        np.testing.assert_allclose(
            ahmed.preload_error(peaks, normal[1]),
            [[1.3164, 2.9648, 0.1359], [0.2948, 3.1192, 0.1482]],
            atol=5e-5,
        )
        np.testing.assert_allclose(sweeps[:, :, 20], [[37.42, 47.46], [38.41, 39.58]], atol=0.01)
        up, down = (waves[k][1] for k in ("69up", "69down"))
        self.assertGreater(min(up[:, 2]), 14)
        self.assertLess(min(down[:, 2]), 1.3)
        self.assertLess(ahmed.harmonic_error(up, 310, 1), 0.03)
        self.assertGreater(ahmed.harmonic_error(down, 310, 1), 0.31)
        self.assertLess(ahmed.harmonic_error(down, 310, 5), 0.024)
        f = waves["66M"][1]
        low = f[f[:, 2].argmin()]
        self.assertAlmostEqual(low[2], 0.74, delta=0.01)
        self.assertGreater(np.linalg.norm(low[:2]), 6.7)
