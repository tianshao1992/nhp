"""离线检查 / No network requests. Only the NDCSI4 checks need a cached mesh."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from examples.shroud import geometry
from examples.shroud.geometry import MESH
from nhp.models.ndcsi4 import ROT, connections, simple
from nhp.models.ndcsi4 import patch as face_patch


class FaceTests(unittest.TestCase):
    def test_invalid_cached_mesh_is_rejected_without_overwrite(self):
        with TemporaryDirectory() as folder, patch("nhp.models.ndcsi4.urlopen") as fetch:
            path = Path(folder) / MESH.name
            path.write_bytes(b"other mesh")
            with self.assertRaisesRegex(ValueError, "Unexpected version"):
                simple(folder, download=True)
            fetch.assert_not_called()
            self.assertEqual(path.read_bytes(), b"other mesh")

    def test_nonuniform_nodal_areas_follow_contact_order(self):
        # 不等距 3 × 3 面片 / Nine rectangles with widths 1, 2, 3 and heights 2, 3, 4.
        x = np.array([[r, z, h] for h in [0, 1] for z in [0, 2, 5, 9] for r in [0, 1, 3, 6]])
        origin = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10])
        cells = origin[:, None] + [0, 1, 5, 4, 16, 17, 21, 20]
        side = np.random.default_rng(12).permutation(16)
        _, nodal = face_patch(x, cells, side)
        expected = np.outer([1, 2.5, 3.5, 2], [0.5, 1.5, 2.5, 1.5])
        np.testing.assert_allclose(nodal, expected.ravel()[side])
        self.assertAlmostEqual(nodal.sum(), 54)
        with self.assertRaises(ValueError):
            face_patch(x, cells[:-1], side)


@unittest.skipUnless(
    MESH.is_file() and find_spec("skfem"), "Requires cached H8 mesh and scikit-fem"
)
class ShroudGeometryTests(unittest.TestCase):
    def test_rotated_disk_but_independent_shroud_nodes(self):
        x, cells, groups, fe, t0, t1, crown, weights = geometry.sector()
        self.assertEqual((x.shape, cells.shape, fe.K.shape), ((572, 3), (303, 8), (1716, 1716)))
        self.assertAlmostEqual(fe.M.sum() / 3, 0.01619653768, places=10)
        self.assertEqual(t0.shape, (1716, 1560))
        self.assertAlmostEqual(weights.sum(), 1.0)
        np.testing.assert_allclose(np.sort(weights) * 36, [1] * 4 + [2] * 8 + [4] * 4, atol=4e-6)
        np.testing.assert_allclose(
            weights @ x[crown[1]], [0.018177463, 0.043884277, 0.0025], atol=1e-9
        )
        q = np.random.default_rng(7).standard_normal(t0.shape[1])
        u = ((t0 + t1) @ q).reshape(-1, 3)
        disk, _ = connections(x, groups)
        np.testing.assert_allclose(u[groups["DIRICHLET"]], 0)
        np.testing.assert_allclose(u[disk[1]], u[disk[0]] @ ROT.T, atol=1e-14)
        self.assertGreater(np.linalg.norm(u[crown[1]] - u[crown[0]] @ ROT.T), 1)
        mismatch, work = geometry._contact(x, t0, t1, crown, weights)
        self.assertLess(mismatch, 2.25e-9)
        self.assertLess(work, 1e-12)

    @unittest.skipUnless(find_spec("matplotlib"), "Requires Matplotlib for the plotted check")
    def test_open_and_tied_full_ring_spectra(self):
        with TemporaryDirectory() as folder, patch.object(geometry, "OUT", Path(folder)):
            hz, ring = geometry.check()
            self.assertTrue((Path(folder) / "geometry.png").is_file())
            rows = (Path(folder) / "geometry.csv").read_text(encoding="utf8").splitlines()
            self.assertEqual(len(rows), 31)
        np.testing.assert_allclose(hz[:, 4, 0], [2696.62372, 7763.12993], atol=1e-4)
        self.assertTrue(np.all(hz[1] >= hz[0]))
        for rows in ring:
            np.testing.assert_array_equal(np.unique(rows[:, 0]), np.arange(5))
            self.assertLess(rows[:, 4:].max(), 1e-7)
