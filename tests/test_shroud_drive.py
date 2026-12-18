"""驱动幅值、擦边与分离 / Offline checks for the EO4 H5 drive sweep."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import tau
from pathlib import Path

import numpy as np

from research.shroud.mesh import INPUTS, OUT

drive = import_module("examples.2022_contadyn_validation.shroud")
MESH = OUT / Path(INPUTS[8][0]).name


class NormalMinimumTests(unittest.TestCase):
    def test_minimum_between_phase_samples(self):
        normal = np.zeros((6, 2))
        normal[0, 0] = 0.75
        normal[5] = [0.6, 0.8]
        self.assertAlmostEqual(drive.minimum(normal), -0.25, places=13)
        with self.assertRaises(ValueError):
            drive.point(1.0, p=0)


@unittest.skipUnless(
    MESH.is_file() and find_spec("skfem"), "Requires cached H8 mesh and scikit-fem"
)
class ShroudDriveTests(unittest.TestCase):
    def test_stick_slip_and_first_open_interval(self):
        _, stick = drive.point(0.01)
        self.assertAlmostEqual(stick["stick"], 1)
        self.assertAlmostEqual(stick["loss_uJ"], 0)
        critical = drive.onset()
        self.assertAlmostEqual(critical, 1.0402413, places=6)
        q, left = drive.point(critical - 1e-4)
        _, right = drive.point(critical + 1e-4, seed=q)
        self.assertGreater(left["slip"], 0.9)
        self.assertEqual(left["open"], 0)
        self.assertGreater(right["open"], 0)
        self.assertGreater(right["peak_gap_um"], 0)
        self.assertAlmostEqual(drive.onset(1.05 * drive.PRELOAD), 1.05 * critical, places=7)

    def test_independent_phase_grid_and_joint_scaling(self):
        # 直接重建法向波形 / Compare clipped normal force, duration and gap on a dense grid.
        q, row = drive.point(2.0)
        pairs = q.numpy().reshape(6, 2, 2)
        phase = np.arange(65536) * tau / 65536
        normal = np.exp(1j * np.outer(phase, np.arange(6))) @ (pairs[:, 0, 1] - 1j * pairs[:, 1, 1])
        trial = drive.PRELOAD + drive.KN * normal.real
        self.assertAlmostEqual(row["normal_dc_um"], normal.real.mean(), places=12)
        self.assertAlmostEqual(row["normal_mean_N"], np.maximum(trial, 0).mean(), places=8)
        self.assertAlmostEqual(row["gap_to_compression"], -trial.min() / drive.PRELOAD, places=7)
        self.assertLess(abs(row["open"] - np.mean(trial < 0)), 2 / len(phase))
        self.assertAlmostEqual(row["axial_um"], 8.0211101, places=6)
        self.assertAlmostEqual(row["loss_uJ"], 2.2110939, places=6)
        # 同比缩放时，力和位移各乘 s，回线面积乘 s²。
        scale = 1.05
        scaled, shifted = drive.point(2.0 * scale, drive.PRELOAD * scale)
        np.testing.assert_allclose(scaled.numpy(), q.numpy() * scale, atol=1e-9)
        self.assertAlmostEqual(shifted["loss_uJ"], row["loss_uJ"] * scale**2, places=8)
        self.assertAlmostEqual(shifted["open"], row["open"], places=9)
