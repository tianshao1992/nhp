"""TD-45 readout tests use synthetic pixels, never vendor images or a network."""

import unittest
from io import BytesIO
from unittest.mock import patch

import numpy as np

from research.mistuning import rotor_reference as rr


def curve(mistuned):
    # Two curves share the same colour. The second one must not shift the top stroke.
    if mistuned:
        pixels = np.zeros((409, 480, 3), np.uint8)
        pixels[213:217, 101:331, 2] = 255
        pixels[269:274, 101:331, 2] = 255
    else:
        pixels = np.zeros((338, 428, 3), np.uint8)
        pixels[163:166, 74:285, 1] = 255
    return pixels


def bars(mistuned):
    if mistuned:
        pixels = np.zeros((420, 480, 3), np.uint8)
        pixels[221:361, 63:401, 1:] = 255
        pixels[80:361, 71:84, 1:] = 255
    else:
        pixels = np.zeros((394, 479, 3), np.uint8)
        pixels[106:343, 57:410, 2] = 55
    return pixels


class RotorReferenceTest(unittest.TestCase):
    def test_original_frames_and_truncated_axis(self):
        for case in (False, True):
            with patch.object(rr, "_image", side_effect=[curve(case), bars(case)]):
                ref = rr.read(case)
            self.assertEqual(ref.frequency.size, 50)
            np.testing.assert_allclose(
                ref.frequency[[0, ref.frame, -1]],
                [504.76, 522.76, 553.76] if case else [514.26, 522.76, 538.76],
            )
            np.testing.assert_allclose(ref.envelope * 1e6, 50 if case else 60)
            blades = np.full(22, 40 if case else 80)
            if case:
                blades[1] = 65
            np.testing.assert_allclose(ref.blades * 1e6, blades)

    def test_peak_bin_changes_with_one_pixel_offset(self):
        pixels = curve(True)
        pixels[193:217, 162, 2] = 255
        pixels[194:217, 165:167, 2] = 255
        peak = rr._envelope(pixels, True).argmax()
        moved = rr._envelope(pixels, True, shift=-1).argmax()
        self.assertEqual((peak, moved), (13, 14))

    def test_reject_missing_or_changed_graphics(self):
        pixels = bars(True)
        pixels[:, 71:85] = 0
        with self.assertRaisesRegex(ValueError, "sector 2"):
            rr._bars(pixels, True)
        pixels = curve(False)
        pixels[:, 100] = 0
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            rr._envelope(pixels, False)
        for method in (rr._envelope, rr._bars):
            with self.assertRaisesRegex(ValueError, "size"):
                method(pixels, True)

    def test_compare_separates_band_and_frame(self):
        freq = rr.frequency(True)
        amp = np.ones((50, 22)) * 1e-5
        amp[13, 9] *= 4
        amp[18, 1] *= 2
        ref = rr.Reference(freq, amp.max(1), amp[18], 18, 10)
        result = rr.compare(ref, freq, -1j * amp)
        self.assertEqual(result["peak_sector"], 10)
        self.assertEqual(result["frame_sector"], 2)
        self.assertEqual(result["peak_error"], 0.0)
        self.assertEqual(result["frame_error"], 0.0)
        shifted = rr.compare(ref, freq, np.roll(amp, 1, axis=1))
        self.assertEqual(shifted["envelope_l2"], 0.0)
        self.assertGreater(shifted["blades_l2"], 0.2)
        scaled = rr.compare(ref, freq, amp * 0.9)
        for key in ("frame_error", "peak_error"):
            self.assertAlmostEqual(scaled[key], -0.1)
        for key in ("envelope_l2", "blades_l2"):
            self.assertAlmostEqual(scaled[key], 0.1)
        self.assertAlmostEqual(rr.compare(ref, freq, np.roll(amp, 1, axis=0))["peak_shift_hz"], 1.0)
        for f, y in ((freq + 0.5, amp), (freq, amp.T), (freq, amp * np.nan)):
            with self.assertRaises(ValueError):
                rr.compare(ref, f, y)

    def test_source_hash_before_decoding(self):
        with (
            patch.object(rr, "urlopen", return_value=BytesIO(b"changed")),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            rr._image(21)
