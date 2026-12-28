"""Offline regressions for Ye et al. (2019). The published files are optional."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from research.mistuning import steam


def synthetic_xml():
    header = (
        "<th>x</th>" * 3
        + "<th>SG Measurements</th><th>BTT Measurements</th><th>Relative Errors</th>"
    )
    rows = []
    for item in steam.QUANTITIES:
        for eo in steam.ORDERS:
            for blade in reversed(steam.BLADES):
                row = (item, eo, blade, "0.5000", "0.4500", "−10.000%")
                rows.append("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>")
    return (
        "<article><article-id pub-id-type='doi'>10.3390/s19112501</article-id>"
        "<table-wrap id='sensors-19-02501-t001'><table>"
        f"<thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody>"
        "</table></table-wrap></article>"
    )


class SteamTest(unittest.TestCase):
    def test_table_labels_percent_and_duplicates(self):
        xml = synthetic_xml()
        table = steam._table(xml)
        self.assertEqual(table.shape, (2, 2, 2, 3))
        np.testing.assert_allclose(steam.errors(table), -10)
        np.testing.assert_allclose(table[..., 2], -10)
        for invalid in (
            xml.replace("52</td>", "11</td>", 1),
            xml.replace("SG Measurements", "BTT Measurements"),
            xml.replace("0.5000", "0", 1),
            xml.replace("0.4500", "nan", 1),
            xml.replace("%", "", 1),
        ):
            with self.assertRaises(ValueError):
                steam._table(invalid)

    def test_wrong_digest(self):
        with patch("pathlib.Path.read_bytes", return_value=b"<article/>"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                steam.read()

    def test_single_sided_orders_and_nyquist(self):
        n = np.arange(80)
        amp = 1 + 0.2 * np.sin(2 * np.pi * n * 8 / 80) + 0.03 * (-1.0) ** n
        expected = np.zeros(40)
        expected[7], expected[-1] = 0.2, 0.03
        np.testing.assert_allclose(steam.spectrum(amp), expected, atol=1e-15)
        for bad in (amp[:-1], -amp, np.full(80, np.nan)):
            with self.assertRaises(ValueError):
                steam.spectrum(bad)

    def test_cross_interval_and_occlusion(self):
        rgb = np.full((360, 740, 3), 255, dtype=np.uint8)
        rgb[[29, 46, 132, 329], 94:705] = 38
        rgb[29:330, [94, 704]] = 38
        rgb[195:206, 101] = (255, 0, 0)
        rgb[218:226, 101] = (0, 0, 255)
        freq, width = steam._crosses(rgb, 0.80, 0.84)
        self.assertAlmostEqual(freq[0, 0], 0.84 - 171 * 0.04 / 300)
        self.assertAlmostEqual(width[0, 0], 0.04 / 300)
        self.assertGreater(width[1, 0], width[0, 0])
        self.assertTrue(np.isnan(freq[:, 1:]).all())
        rgb[194, 101] = (255, 0, 0)
        with self.assertRaisesRegex(ValueError, "span"):
            steam._crosses(rgb, 0.80, 0.84)

    @unittest.skipUnless((steam.DATA / "ye2019.xml").is_file(), "Optional Table 1 not cached")
    def test_published_errors(self):
        table = steam.read()
        err = steam.errors(table)
        np.testing.assert_allclose(err, table[..., 2], rtol=0, atol=0.0005)
        np.testing.assert_allclose(abs(err).max((1, 2)), [0.348265, 23.433038], atol=1e-6)

    @unittest.skipUnless(
        all((steam.DATA / f).is_file() for f in steam.SOURCES)
        and find_spec("pypdf")
        and find_spec("PIL"),
        "Optional PDF, XML, pypdf and Pillow required",
    )
    def test_real_order_and_run_discrepancy(self):
        fig = steam.figures()
        np.testing.assert_array_equal(np.isfinite(fig.frequency).sum(-1), [[77, 76], [80, 80]])
        _, valid = steam.compare(fig, steam.read())
        np.testing.assert_array_equal(valid.sum((1, 2)), [4, 0])
        np.testing.assert_array_equal(
            steam.spectrum(fig.amplitude).argmax(-1) + 1, [[8, 10], [8, 10]]
        )
        fit = steam.spectrum(fig.fitted)
        self.assertEqual(fit[0, 1].argmax() + 1, 1)
        np.testing.assert_array_equal(fit[..., 1:-1].argmax(-1) + 2, [[8, 10], [8, 10]])
        # 图 10b 中 1 像素的有序扰动可交换两个主峰。No measurement noise is inferred.
        a = fig.amplitude[0, 1]
        phase = np.angle(np.fft.rfft(a)[1])
        shifted = a + np.cos(2 * np.pi * np.arange(80) / 80 + phase) / 162
        self.assertEqual(steam.spectrum(shifted).argmax() + 1, 1)
