"""Mode identification and the two limits of closed double-dovetail contacts."""

import unittest

import numpy as np

from research.mistuning import botto, botto_fe


class DovetailFETest(unittest.TestCase):
    def test_plane_components(self):
        points = np.array([[x, y, 5 - x] for x in range(3) for y in range(-5, 6)])
        t = botto_fe.tangents(points)
        np.testing.assert_allclose(t.T @ t, np.eye(2), atol=1e-14)
        np.testing.assert_allclose([1, 0, 1] @ t, 0, atol=1e-14)
        with self.assertRaises(ValueError):
            botto_fe.tangents(points[:11])
        points[0, 0] += 1
        with self.assertRaises(ValueError):
            botto_fe.tangents(points)

    def test_select_by_shape_not_ordinal_order(self):
        shape = np.zeros((5, 3, 4))
        shape[:, 1, 0] = 1
        shape[:, 2, 1] = [0.1, 1, 0.01, -1, -0.1]
        shape[:, 2, 2] = [0.1, 0.2, 1, 0.2, 0.1]
        shape[:, 2, 3] = [0.1, 0.9, -1, 0.9, 0.1]
        for line in (shape, -shape, shape[::-1]):
            np.testing.assert_array_equal(botto_fe.bending(line), [2, 1])
        shape[:, 2, 3] = 1
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            botto_fe.bending(shape)
        with self.assertRaisesRegex(ValueError, "Missing"):
            botto_fe.bending(shape[:, :, :2])

    def test_shift_invert_near_free_direction(self):
        f = np.r_[0.15, np.arange(1, 13) * 120.0]
        m = np.diag(np.linspace(0.1, 1, len(f)))
        k = m * (2 * np.pi * f) ** 2
        eig, v = botto_fe.modes(k, m)
        np.testing.assert_allclose(np.sqrt(eig) / (2 * np.pi), f[:6], atol=1e-7)
        self.assertLess(botto_fe.residual(k, m, eig[1:], v[:, 1:]), 1e-10)

    def test_do_not_clip_outside_observations(self):
        loads = np.array([1, 3])
        high, low = np.array([4, 8]), np.array([2, 4])
        cases = np.array([[2.0, 7], [2.0, 0.5], [1.0, 2.0]])
        hi, lo, g = botto_fe.compare(loads, high, low, cases)
        np.testing.assert_allclose(hi, [6, 6, 4])
        np.testing.assert_allclose(lo, [3, 3, 2])
        self.assertGreater(g[0], 1)
        self.assertLess(g[1], 0)
        self.assertEqual(g[2], 0)
        with self.assertRaises(ValueError):
            botto_fe.compare(loads, high, low, np.array([[4, 6]]))
        with self.assertRaises(ValueError):
            botto_fe.compare(loads, low, high, cases)

    @unittest.skipUnless(botto.ARCHIVE.is_file(), "Original optional archive required")
    def test_real_closed_interfaces(self):
        data = botto_fe.read(botto.ARCHIVE, check=True)
        pairs = data["CONNECTIVITY"].astype(int) - 1
        for release, expected in ((False, [550.38566, 1471.549]), (True, [358.079, 1028.538])):
            joint = botto_fe.Joint(data, release)
            self.assertEqual(joint.T.shape, (1968, 1134 if release else 870))
            # Opposing 45-degree faces, independent of the SVD basis.
            normals = np.array([[1, 0, -1], [1, 0, 1], [-1, 0, -1], [-1, 0, 1]])
            for i, normal in enumerate(normals):
                block = pairs[i * 33 : (i + 1) * 33]
                jump = joint.T[block[:, :3]] - joint.T[block[:, 3:]]
                np.testing.assert_allclose(normal @ jump, 0, atol=5e-8)
                self.assertEqual(np.linalg.matrix_rank(jump[0]), 2 if release else 0)
            k, m = joint.assemble(2, joint.support())
            k0, m0 = joint.dense(data, 2)
            np.testing.assert_allclose(k, k0, rtol=2e-13, atol=1e-9)
            np.testing.assert_allclose(m, m0, rtol=2e-13, atol=1e-15)
            eig, v = botto_fe.modes(k, m)
            ids = joint.bending(v)
            np.testing.assert_array_equal(ids, np.array([0, 2]) + release)
            self.assertLess(botto_fe.residual(k, m, eig[ids], v[:, ids]), 1e-9)
            np.testing.assert_allclose(np.sqrt(eig[ids]) / (2 * np.pi), expected, atol=0.001)
