"""离线 TD-13 核验。Synthetic tests run independently of ANSYS files."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from research.mistuning import impeller as td


class ImpellerTest(unittest.TestCase):
    def test_quadratic_simplex(self):
        xyz = np.vstack((np.zeros(3), np.eye(3)))
        a, b = np.array([(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]).T
        mesh = SimpleNamespace(
            xyz=np.vstack((xyz, (xyz[a] + xyz[b]) / 2)),
            tetra=np.arange(10)[None, :],
            pressure=np.array([[0, 1, 2, 4, 5, 6]]),
        )
        np.testing.assert_allclose(td.volumes(mesh), [1 / 6])
        np.testing.assert_allclose(td.resultant(mesh), [0, 0, -10])
        # Invert the solid while retaining edge order.
        mesh.xyz[:, 2] *= -1
        with self.assertRaisesRegex(ValueError, "Jacobian"):
            td.volumes(mesh)

    def test_faces_and_axis(self):
        nodes = np.array([[1, 2, 3, 3, 4, 5, 3, 6]])
        np.testing.assert_array_equal(td._triangles(nodes), np.arange(6)[None, :])
        nodes[0, 6] = 7
        with self.assertRaises(ValueError):
            td._triangles(nodes)
        np.testing.assert_allclose(
            td.rotate(np.array([1, 2, 0]), np.pi / 2), [0, 2, -1], atol=1e-14
        )

    def test_doublets_and_probes(self):
        for case in ("free", "linear", "nonlinear"):
            sector = td.reference(case)
            ring = td.reference(case, full=True)
            self.assertEqual(len(sector), 10)
            np.testing.assert_array_equal(np.flatnonzero(np.diff(sector) == 0), [1, 4, 6, 8])
            self.assertTrue(np.all(np.diff(ring) > 0))
            self.assertLess(np.max(abs(sector / ring - 1)), 3.2e-4)
        self.assertEqual(td.uy_2920().shape, (13,))
        self.assertEqual(td.uy_2920("nonlinear", full=True)[1], 11.14)
        with self.assertRaises(ValueError):
            td.uy_2920("linear")

    def test_reject_unverified_archive(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.zip"
            path.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "2025 R1"):
                td.read(path)
            self.assertEqual(path.read_bytes(), b"invalid")

    @unittest.skipUnless(td.DATA.is_file(), "Optional ANSYS TD-13 archive not cached")
    def test_two_independent_meshes(self):
        sector, ring = td.read(), td.read(full=True)
        self.assertEqual(sector.tetra.shape, (23239, 10))
        self.assertEqual(ring.tetra.shape, (257891, 10))
        self.assertEqual((len(sector.fixed), len(ring.fixed)), (190, 1827))
        self.assertEqual((len(sector.low), len(ring.low)), (2223, 0))
        self.assertEqual((len(sector.shroud), len(sector.impeller)), (403, 165))
        self.assertEqual((len(ring.shroud), len(ring.impeller)), (5953, 1623))
        self.assertEqual(len(sector.pressure), 1866)
        self.assertEqual(len(ring.pressure), 23077)
        self.assertEqual(
            len(set(map(tuple, sector.pressure)) & set(map(tuple, sector.impeller))), 159
        )
        cut = td.rotate(sector.xyz[sector.low]) - sector.xyz[sector.high]
        self.assertAlmostEqual(np.max(np.linalg.norm(cut, axis=1)), 0.008427089, places=8)
        np.testing.assert_allclose(ring.xyz[ring.probes[-1]], sector.xyz[176], atol=1e-7, rtol=0)
        np.testing.assert_allclose(td.resultant(ring), [0, 244770.952, 0], atol=0.001, rtol=0)
        a, b = td.volumes(sector).sum(), td.volumes(ring).sum()
        self.assertAlmostEqual(1e6 * (13 * a / b - 1), 2.892924, places=5)
        self.assertAlmostEqual(1000 * td.RHO * b, 2.49512874, places=7)
