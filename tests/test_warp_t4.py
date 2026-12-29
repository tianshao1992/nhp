"""Physical T4 action, restraint, manufactured load and failure tests."""

import unittest
from importlib.util import find_spec

import numpy as np

from nhp.fem import assemble_t4

X = np.vstack([np.zeros(3), np.eye(3), np.ones(3)])
CELLS = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
MATERIAL = dict(young=10.0, poisson=0.25)


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class WarpT4Tests(unittest.TestCase):
    def setUp(self):
        from nhp.fem.warp_t4 import WarpT4

        self.solver = WarpT4

    def test_free_face_extension_and_shear(self):
        # Node 1 is the only free vertex. V = 1/6, lambda = mu = 4.
        fixed = np.r_[0:3, 6:12]
        op = self.solver(X[:4], CELLS[:1], fixed, device="cpu", **MATERIAL)
        np.testing.assert_array_equal(op.free, [3, 4, 5])
        np.testing.assert_allclose(op.matvec([1, 1, 1]), [2, 2 / 3, 2 / 3], rtol=1e-14)
        np.testing.assert_allclose(op.solve([2, 2, 2]).x, [1, 3, 3], rtol=1e-12)

    @unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem required")
    def test_skew_partial_constraints_and_independent_operator(self):
        import warp as wp

        x = X @ np.array([[2, 0.1, 0.2], [0, 1.5, 0.3], [0.5, 0, 1]]) + [3, 4, 5]
        k = assemble_t4(x, CELLS, density=1, **MATERIAL).K
        fixed = [0, 1, 2, 4, 5, 8]
        free = np.setdiff1d(np.arange(x.size), fixed)
        k = k[free][:, free]
        for device in ["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"]:
            with self.subTest(device=device):
                op = self.solver(x, CELLS, fixed, device=device, **MATERIAL)
                np.testing.assert_allclose(op.scale, 1 / np.sqrt(k.diagonal()), rtol=1e-12)
                for u in (np.arange(len(free), dtype=float), np.eye(len(free))[3]):
                    b = k @ u
                    np.testing.assert_allclose(op.matvec(u), b, rtol=1e-12, atol=1e-12)
                    result = op.solve(b, rtol=1e-10)
                    self.assertTrue(result.converged)
                    np.testing.assert_allclose(result.x, u, atol=1e-8, rtol=1e-8)
                    self.assertLess(np.linalg.norm(k @ result.x - b) / np.linalg.norm(b), 1e-10)

    def test_zero_rhs_and_unfinished_iteration(self):
        op = self.solver(X, CELLS, np.arange(9), device="cpu", **MATERIAL)
        zero = op.solve(np.zeros(6))
        self.assertTrue(zero.converged)
        self.assertEqual(zero.steps, 0)
        b = np.arange(6, dtype=float)
        result = op.solve(b, maxiter=1)
        self.assertEqual(result.steps, 1)
        self.assertFalse(result.converged)
        defect = b - op.matvec(result.x)
        self.assertAlmostEqual(result.residual, np.linalg.norm(defect) / np.linalg.norm(b))
        for invalid in [np.zeros(5), b * 1j, [np.inf] * 6]:
            with self.assertRaises(ValueError):
                op.solve(invalid)
        for kwargs in [dict(rtol=0), dict(maxiter=0), dict(maxiter=True)]:
            with self.assertRaises(ValueError):
                op.solve(b, **kwargs)

    def test_invalid_mesh_constraints_and_material(self):
        for fixed in ([], np.arange(6), np.arange(15), [1, 1, 2, 4, 5, 8], np.arange(9.0)):
            with self.assertRaises(ValueError):
                self.solver(X, CELLS, fixed, device="cpu", **MATERIAL)
        with self.assertRaises(ValueError):
            self.solver(X, CELLS[:, [0, 2, 1, 3]], np.arange(9), device="cpu", **MATERIAL)
        for kwargs in (dict(poisson=0.5), dict(young=0), dict(young=np.nan)):
            with self.assertRaises(ValueError):
                self.solver(X, CELLS, np.arange(9), device="cpu", **(MATERIAL | kwargs))
