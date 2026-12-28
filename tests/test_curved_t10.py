"""Jacobian bounds, control of adjusted midside nodes and failure with fixed boundaries."""

import unittest

import numpy as np

from research.sector_mesh import curved, t10


def element():
    x = np.vstack((np.zeros(3), np.eye(3))) * 0.001
    return np.vstack((x, x[t10.EDGES].mean(1))), np.arange(10)[None, :]


class CurvedTetraTests(unittest.TestCase):
    def test_reconstruct_determinant_between_lattice_points(self):
        x, c = element()
        np.testing.assert_allclose(curved.bounds(x, c), 1, atol=1e-14)
        np.testing.assert_array_equal(curved.adjust(x, c), x)
        rng = np.random.default_rng(194)
        x[4:] += rng.standard_normal((6, 3)) * 2e-5
        lam = rng.dirichlet(np.ones(4), size=150)
        coeff = curved.bounds(x, c)[0]
        z = curved._ALPHA
        b = 6 * np.prod(lam[:, None, :] ** z / np.array([1, 1, 2, 6])[z], axis=2)
        det = np.linalg.det(t10._jacobian(x[c], t10._shape(lam)[1]))[0] / 1e-9
        np.testing.assert_allclose(b @ coeff, det, atol=1e-13)
        self.assertGreater(det.min(), coeff.min())

    def test_four_gauss_points_can_hide_corner_inversion(self):
        x, c = element()
        x[4, 0] = 0.21e-3
        old = x.copy()
        det = np.linalg.det(t10._jacobian(x[c], t10._solid_rule()[1]))
        self.assertGreater(det.min(), 0)
        self.assertLess(curved.bounds(x, c).min(), 0)
        fixed = np.delete(np.arange(10), 4)
        y = curved.adjust(x, c, fixed=fixed)
        np.testing.assert_array_equal(y[fixed], x[fixed])
        np.testing.assert_array_equal(x, old)
        self.assertGreaterEqual(curved.bounds(y, c).min(), 0.01 - 1e-7)
        self.assertAlmostEqual(y[4, 0], 0.2525e-3, places=10)
        with self.assertRaisesRegex(ValueError, "protected"):
            curved.adjust(x, c, fixed=np.arange(10))

    def test_invalid_corner_and_policy(self):
        x, c = element()
        with self.assertRaisesRegex(ValueError, "straight"):
            curved.bounds(-x, c)
        for kwargs in (dict(target=-0.1), dict(limit=0), dict(fixed=[10])):
            with self.assertRaises(ValueError):
                curved.adjust(x, c, **kwargs)
