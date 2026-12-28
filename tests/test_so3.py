"""Independent SO-3 runs. No network or published data required for unit tests."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.mistuning import so3, so3_peaks


class SO3Test(unittest.TestCase):
    def test_bad_cache_is_not_overwritten(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "unrelated"
            path.write_bytes(b"keep")
            for read in (so3.read, so3_peaks.read):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    read(path, download=True)
            self.assertEqual(path.read_bytes(), b"keep")

    def test_outer_crossings_and_partial_pulses(self):
        # Incomplete edge pulses, then two threshold islands in the same passage.
        signal = np.array([7, 0, 0, 0, 1, 5, 0, 7, 0, 0, 0, 8], dtype=np.int16)
        np.testing.assert_allclose(so3.pulses(signal, 3, 2), [(4.5 + 7 + 4 / 7) / 2])
        np.testing.assert_allclose(so3.pulses(signal, 3, 2, interpolate=False), [6])
        self.assertEqual(len(so3.pulses(signal, 3, 1)), 2)
        self.assertEqual(len(so3.pulses(signal, 9, 1)), 0)

    def test_order_and_alignment(self):
        opr = np.arange(6) * 1000
        theta = (np.arange(28) + 0.5) * 360 / 28
        theta[3] += 0.15
        events = (opr[:-1, None] + theta * 1000 / 360).ravel()
        measured = so3.angles(opr, events)
        np.testing.assert_allclose(measured, np.tile(theta, (5, 1)), atol=1e-11)
        pattern = so3.pitch(measured)
        np.testing.assert_allclose(pattern.sum(axis=1), 360)
        shift, rms = so3.register(pattern[0], np.roll(pattern[1], 4))
        self.assertEqual(shift, 4)
        self.assertLess(rms[4], 1e-11)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            so3.register(np.ones(28), np.ones(28))
        with self.assertRaisesRegex(ValueError, "exactly 28"):
            so3.angles(opr, events[1:])
        with self.assertRaisesRegex(ValueError, "increasing"):
            so3.angles(opr, events[::-1])

    def test_calibration_and_missing_pairs(self):
        converter = so3_peaks._axis(np.array([[2, 1], [5, 7], [8, 13]]))
        self.assertAlmostEqual(converter(9), 15)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            so3_peaks._axis(np.array([[2, 1], [5, 7], [8, 12]]))
        x = np.arange(10.0, 15.0)[None, :]
        amp = np.ones_like(x)
        eo9 = so3_peaks.Peaks(amp, x)
        eo8 = so3_peaks.Peaks(amp.copy(), 1.05 * x)
        eo8.hz[0, 1] = np.nan
        eo8.hz[0, 2] = 99
        eo8.mm_pp[0, 2] = 0.15
        pred, weak = so3_peaks.transfer(eo9, eo8)
        self.assertTrue(np.isnan(pred[:, 0, 1]).all())
        self.assertTrue(weak[1, 0, 2])
        self.assertFalse(weak[0, 0, 2])
        self.assertAlmostEqual(pred[2, 0, 2], 12.6)
        self.assertAlmostEqual(pred[0, 0, 2], (10 + 13 + 14) * 1.05 / 3)
        eo8.hz[0, 2] = 131
        eo8.mm_pp[0, 2] = 2
        # A held-out blade cannot affect its own fitted frequency.
        np.testing.assert_allclose(so3_peaks.transfer(eo9, eo8)[0][:, 0, 2], pred[:, 0, 2])
        eo8.hz[0, :3] = np.nan
        with self.assertRaisesRegex(ValueError, "three positive"):
            so3_peaks.transfer(eo9, eo8)

    @unittest.skipUnless(so3.ARCHIVE.is_file(), "Optional Mendeley archive not cached")
    def test_three_optical_probes(self):
        data = so3.read()
        opr = so3.pulses(data["OPR"], 2550, 4000)
        rpm = 60 * so3.FS / np.diff(opr)
        self.assertEqual(len(rpm), 1289)
        np.testing.assert_allclose([rpm.min(), rpm.max()], [1276.41, 2087.63], atol=0.005)
        profiles = []
        for name in so3.PROBES:
            profile = so3.pitch(so3.angles(opr, so3.pulses(data[name], 700, 100)))
            self.assertEqual(profile.shape, (1289, 28))
            profiles.append(profile)
        pitch = np.array(profiles)
        train = pitch[:, :644].mean(axis=1)
        test = pitch[:, 644:]
        rms = np.sqrt(np.mean((test - train[:, None, :]) ** 2, axis=(1, 2)))
        np.testing.assert_allclose(rms, [0.017868, 0.018352, 0.018359], atol=1e-6)
        for mean in (train, test.mean(axis=1)):
            self.assertEqual([so3.register(mean[0], p)[0] for p in mean], [0, 25, 24])
        high = so3.pulses(data["OS-T-H"], 2200, 100)
        with self.assertRaisesRegex(ValueError, "1289 turns"):
            so3.angles(opr, high)

    @unittest.skipUnless(
        so3_peaks.PDF.is_file() and find_spec("pypdf"), "Optional PDF and pypdf required"
    )
    def test_published_peaks(self):
        data = so3_peaks.read()
        self.assertEqual(sum(np.isfinite(p.mm_pp).sum() for p in data.values()), 363)
        self.assertEqual(sum(np.isfinite(p.hz).sum() for p in data.values()), 223)
        self.assertTrue(np.isnan(data["14"].mm_pp[0, 4]))
        self.assertTrue(np.isnan(data["14"].hz[0, 4]))
        np.testing.assert_array_equal(data["19b"].mm_pp.argmax(axis=1) + 1, [25, 13, 9])
        pred, weak = so3_peaks.transfer(data["12b"], data["14"])
        truth = data["14"].hz
        rms = np.sqrt(np.nanmean((pred - truth) ** 2, axis=2))
        np.testing.assert_allclose(
            rms, [[25.987, 26.789], [9.230, 18.211], [6.569, 19.968]], atol=0.0006
        )
        np.testing.assert_array_equal(weak.any(axis=0), abs(pred[2] - truth) > 0.01 * truth)
        self.assertEqual(weak[0].sum(), 3)
        self.assertEqual(weak[1].sum(), 3)
