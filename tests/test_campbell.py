"""Offline intersections and an optional check of the industrial FE tables."""

import unittest
from hashlib import sha256
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from research.mistuning import campbell


class CampbellTest(unittest.TestCase):
    def test_units_and_band(self):
        # 90 Hz at EO2 occurs at 2700 rpm. The left speed grid point is outside the band.
        result = campbell.crossings([2400, 3000], [[90], [90]])
        self.assertEqual(result, [(1, 2, 2700)])

    def test_same_order_multiple_roots_and_knot(self):
        speed = [600, 1200, 1800, 2400, 3000]
        modal = [[12], [18], [32], [40], [51]]
        hits = campbell.crossings(speed, modal, orders=[1], band=(900, 2400))
        self.assertEqual(hits, [(1, 1, 900), (1, 1, 1500), (1, 1, 2400)])

    def test_degenerate_and_invalid_grids(self):
        with self.assertRaisesRegex(ValueError, "coincident"):
            campbell.crossings([2400, 3000], [[40], [50]])
        for grid in ([2600, 3000], [3000, 2400], [2400, 2400]):
            with self.assertRaisesRegex(ValueError, "rpm"):
                campbell.crossings(grid, [[40], [49]])
        with self.assertRaisesRegex(ValueError, "Hz"):
            campbell.crossings([2400, 3000], [[40], [np.nan]])
        with self.assertRaisesRegex(ValueError, "orders"):
            campbell.crossings([2400, 3000], [[40], [49]], orders=[0])

    def test_dynamic_cover_and_changed_cells(self):
        text = f"doi:{campbell.DOI} "
        for i, n in ((4, 1), (6, 5)):
            text += (
                f"Table {i}. Natural Frequency of {n} blade system with rotational speed "
                "Speed Natural Frequency (Hz) rad/sec Hz rpm 1 2 3 4 5 6 42 Figure 1. "
                f"Table {i + 1} Critical Speed {n} blade system between 2500-3000 rpm "
                "No Mode Critical speed (rpm) Excitation frequency ratio 1 1 2401 1x "
            )
        cells = ["42", "1 1 2401 1x"] * 2
        digest = sha256("\n".join(cells).encode()).hexdigest()
        with patch.object(campbell, "TABLE_DIGEST", digest):
            for cover in ("2026/01", "2026/02"):
                self.assertEqual(campbell._sections(cover + "\n" + text), cells)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                campbell._sections(text.replace("2401", "2402", 1))
            with self.assertRaisesRegex(ValueError, "Tables"):
                campbell._sections(text.replace("rad/sec", "rpm", 1))

    def test_shaft_hz_and_rpm_are_distinct(self):
        rows = " ".join(f"{2 * np.pi * n:.2f} {n} {n * 60} 1 2 3 4 5 6" for n in range(1, 7))
        case = campbell._case(1, rows, "1 1 60 1x")
        self.assertEqual(case.rpm[-1], 360)
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            campbell._case(1, rows.replace("360", "6"), "1 1 60 1x")

    @unittest.skipUnless(campbell.DATA.is_file() and find_spec("pypdf"), "Optional PDF and pypdf")
    def test_kokong_tables_and_abstract(self):
        single, group, abstract = campbell.read()
        self.assertEqual(abstract, (2648, 2563))
        self.assertEqual(group.reported[0], (2, 3, 2548.4))
        self.assertGreater(abs(group.reported[0].rpm - abstract[0]), 99.0)
        for case, count in ((single, 3), (group, 2)):
            roots = campbell.crossings(case.rpm, case.hz)
            self.assertEqual(len(roots), count)
            for root, ref in zip(roots, case.reported, strict=True):
                self.assertEqual(root[:2], ref[:2])
                self.assertLess(abs(root.rpm - ref.rpm), 0.06)
                f = np.interp(root.rpm, case.rpm, case.hz[:, root.mode - 1])
                self.assertLess(abs(f - root.rpm * root.eo / 60), 1e-10)
            frozen = np.broadcast_to(case.hz[-1], case.hz.shape)
            self.assertEqual(len(campbell.crossings(case.rpm, frozen)), count - 1)
