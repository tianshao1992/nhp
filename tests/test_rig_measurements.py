"""Synthetic checks without redistributing publisher images or observations."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from research.mistuning import rig_measurements as rig


class MeasurementTests(unittest.TestCase):
    def test_mean_of_squared_frequencies_and_rounding(self):
        # +10% and -10% frequency are not a centred eigenvalue perturbation.
        mean, valid = rig.modal_audit([[21, 1.1, -0.3], [-19, -1.0, 0.3]])
        np.testing.assert_allclose(mean, [1.0, 0.05, 0.0])
        self.assertEqual(valid.tolist(), [False, True, True])
        with self.assertRaises(ValueError):
            rig.modal_audit([[0, -100]])

    def test_hidden_block_does_not_enter_fit(self):
        x = np.array([np.arange(1, 49), 490 + np.arange(48)])
        y = x * [[0.8], [1.0]] + [[0.0], [-3.0]]
        plain, scaled = rig.holdout(x, y)
        np.testing.assert_allclose(scaled, y)
        self.assertGreater(abs(plain - y).max(), 5)
        y[:, :12] += 18.0
        for new, old in zip(rig.holdout(x, y), (plain, scaled), strict=True):
            np.testing.assert_allclose(new[:, :12], old[:, :12])
        with self.assertRaises(ValueError):
            rig.holdout(x, y[:, 1:])

    def test_centres_at_known_columns_crossing_horizontal_line(self):
        y, x = np.ogrid[:160, :1400]
        # A horizontal line alone has less contrast than the circular markers.
        mask = np.zeros((160, 1400), bool)
        mask[77:84] = True
        height = np.tile([45, 80, 112, 95], 12)
        for i, h in enumerate(height, 1):
            mask |= (x - 28 * i) ** 2 + (y - h) ** 2 <= 11.5**2
        values, score = rig.markers(mask, (0, 1400, 0, 160, 20, 180))
        np.testing.assert_allclose(values, 180 - height, atol=1.0)
        self.assertGreater(score.min(), 0.4)
        _, flat = rig.markers(np.zeros_like(mask), (0, 1400, 0, 160, 20, 180))
        np.testing.assert_array_equal(flat, 0.0)

    def test_overlay_uses_second_figure_without_filling_from_neighbours(self):
        a, b = (np.ones((2, 2, 2, 48)) for _ in range(2))
        a[0, 0, 1, 3] = 0.1
        b[0, 0, 0, 3] = 7.0
        with patch.object(rig, "read_chart", side_effect=[a, b]):
            self.assertEqual(rig.blade_peaks([None, None])[0, 0, 3], 7.0)
        b[0, 0, 1, 3] = 0.1
        with (
            patch.object(rig, "read_chart", side_effect=[a, b]),
            self.assertRaisesRegex(ArithmeticError, "marker"),
        ):
            rig.blade_peaks([None, None])

    def test_difference_percentages_are_not_a_third_configuration(self):
        xml = b'<article><article-id pub-id-type="doi">10.3390/app142210597</article-id></article>'
        summary = [["a", "b", "2 unit", "1 unit"]] * 6
        rows = [["Experimental", "2", "2"], ["Numerical", "3", "4"], ["Difference", "1%", "2%"]]
        with patch.object(rig, "table", side_effect=[summary, rows, rows, rows]):
            measured, simulated = rig.read48(xml)
        np.testing.assert_array_equal(measured[:, :, 0], 2.0)
        np.testing.assert_array_equal(simulated, [[3.0, 4.0]] * 3)

    def test_reject_replaced_files_and_swapped_articles(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "arias.xml"
            path.write_bytes(b"<article/>")
            with self.assertRaisesRegex(ValueError, "version"):
                rig.source(path.parent, path.name, download=True)
            self.assertEqual(path.read_bytes(), b"<article/>")
            for read in (rig.read18, rig.read48):
                with self.assertRaisesRegex(ValueError, "source"):
                    read(path.read_bytes())
