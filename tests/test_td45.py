"""TD-45 曲面映射回归 / Synthetic Q8 faces only, no vendor files required."""

import unittest
from io import BytesIO
from zipfile import ZipFile, ZipInfo

import numpy as np

from research.full_annulus import td45
from research.full_annulus.td45 import project, surface

UV = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]])
PLANE = np.column_stack((UV, np.zeros(8)))


class ArchiveTests(unittest.TestCase):
    @staticmethod
    def member(separator):
        # Windows ZipInfo normalizes the display name. Write the same raw
        # separator to the directory and the local header on both platforms.
        info = ZipInfo("td-45" + separator + "ND_0.csv")
        info.filename = info.orig_filename
        return info

    def test_read_exact_member_with_either_separator(self):
        for sep in ("/", "\\"):
            with self.subTest(sep=sep), ZipFile(BytesIO(), "w") as archive:
                archive.writestr("other/ND_0.csv", b"wrong")
                archive.writestr(self.member(sep), b"pressure")
                self.assertEqual(td45.read_member(archive, "ND_0.csv"), b"pressure")
                with self.assertRaises(KeyError):
                    td45.read_member(archive, "nd_0.csv")

    def test_separator_collision_is_ambiguous(self):
        with ZipFile(BytesIO(), "w") as archive:
            archive.writestr(self.member("/"), b"first")
            archive.writestr(self.member("\\"), b"second")
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                td45.read_member(archive, "ND_0.csv")


class FaceProjectionTests(unittest.TestCase):
    def test_plane_and_jacobian(self):
        uv = np.array([[0, 0], [-0.4, 0.9], [0.7, -0.3]])
        faces = np.repeat(PLANE[None], len(uv), axis=0)
        x, du, dv = surface(faces, uv)
        np.testing.assert_allclose(x, np.column_stack((uv, np.zeros(len(uv)))), atol=1e-14)
        np.testing.assert_allclose(du, np.tile([1, 0, 0], (len(uv), 1)), atol=1e-14)
        np.testing.assert_allclose(dv, np.tile([0, 1, 0], (len(uv), 1)), atol=1e-14)

    def test_quadratic_jacobian_and_normal(self):
        # z = u²/4 + v²/8 checks midside shape functions and the normal orientation.
        face = PLANE.copy()
        face[:, 2] = UV[:, 0] ** 2 / 4 + UV[:, 1] ** 2 / 8
        u, v = 0.5, -0.6
        x, du, dv = surface(face[None], np.array([[u, v]]))
        np.testing.assert_allclose(x[0], [u, v, u**2 / 4 + v**2 / 8])
        np.testing.assert_allclose(du[0], [1, 0, u / 2], atol=1e-14)
        np.testing.assert_allclose(dv[0], [0, 1, v / 4], atol=1e-14)
        n = np.array([-u / 2, -v / 4, 1.0])
        n /= np.linalg.norm(n)
        actual, gap, _, error = project(x + 0.01 * n, face[None])
        np.testing.assert_allclose(actual[0], n, atol=1e-12)
        self.assertAlmostEqual(gap[0], 0.01)
        self.assertLess(error[0], 1e-12)

    def test_projection_with_two_faces_and_signed_offsets(self):
        faces = np.stack([PLANE, PLANE + [2, 0, 0]])
        points = np.array([[2.5, 0, -0.1], [0, 0.3, 0.2]])
        n, gap, face, err = project(points, faces)
        np.testing.assert_array_equal(face, [1, 0])
        np.testing.assert_allclose(n, [[0, 0, 1], [0, 0, 1]], atol=1e-14)
        np.testing.assert_allclose(gap, [-0.1, 0.2])
        self.assertLess(err.max(), 1e-14)

    def test_reject_outside_or_ambiguous_projections(self):
        with self.assertRaises(ValueError):
            project(np.array([[1.1, 0, 0]]), PLANE[None])
        with self.assertRaises(ValueError):
            project(np.array([[0, 0, 0.1]]), np.stack([PLANE, PLANE]))
