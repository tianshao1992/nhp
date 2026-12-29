"""Dirichlet projection, BSR reuse and residual checks without external inputs."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from scipy.sparse.linalg import spsolve

from nhp.fem import assemble_h8, assemble_t4

X = np.vstack((np.zeros(3), np.eye(3)))
T = np.array([[0, 1, 2, 3]])
CUBE = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)
HEX = np.arange(8)[None, :]
ARGS = dict(young=10.0, poisson=0.25)


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class StaticTests(unittest.TestCase):
    def model(self, fixed=range(9), x=X, cells=T, device="cpu", **kwargs):
        from nhp.fem.warp_static import WarpStatic

        return WarpStatic(x, cells, fixed, device=device, **(ARGS | kwargs))

    def test_uniaxial_tet_and_no_host_matrix(self):
        # V=1/6, lambda + 2 mu=12 so u_z=1/2 under a unit apex load.
        with patch("nhp.fem.warp._csr", side_effect=AssertionError):
            model = self.model()
            b = np.zeros(12)
            b[-1] = 1
            b[0] = 1e8
            result = model.solve(b)
            self.assertLessEqual(result.residual, 1e-8)
            self.assertAlmostEqual(result.x[-1], 0.5)
            self.assertTrue((result.x[:9] == 0).all())
            b[-1] = 0
            self.assertEqual(model.solve(b).iterations, 0)

    @unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem required")
    def test_component_constraints_and_repeated_loads(self):
        import warp as wp

        fixed = np.array([0, 1, 2, 4, 5, 8])
        for x, cells, assembly in [(X, T, assemble_t4), (CUBE, HEX, assemble_h8)]:
            free = np.setdiff1d(np.arange(x.size), fixed)
            a = assembly(x, cells, density=1, **ARGS).restrict(free).K
            for device in ["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"]:
                with self.subTest(device=device, width=cells.size):
                    model = self.model(fixed, x, cells, device)
                    for seed in (12, 17):
                        b = np.random.default_rng(seed).normal(size=x.size)
                        sol = model.solve(b, rtol=1e-9)
                        np.testing.assert_array_equal(sol.x[fixed], 0)
                        ref = spsolve(a, b[free])
                        np.testing.assert_allclose(sol.x[free], ref, atol=1e-8, rtol=1e-8)
                        self.assertLessEqual(sol.residual, 1e-9)

    def test_supports_and_material(self):
        for fixed in ([], [0, 1, 2, 3, 4, 5], range(12), [1, 2, 3, 4, 5, 5], range(-1, 7)):
            with self.assertRaises(ValueError):
                self.model(fixed)
        with self.assertRaises(ValueError):
            self.model(poisson=0.5)
        with self.assertRaises(ValueError):
            self.model(x=np.vstack((X, X + 4)), cells=np.vstack((T, T + 4)))
        with self.assertRaises(ValueError):
            self.model(cells=T[:, ::-1][:, [1, 0, 2, 3]])

    def test_bad_loads_budget_and_false_convergence(self):
        model = self.model(range(9), CUBE, HEX)
        b = np.arange(24.0)
        for v in (b[:-1], b * np.nan, b.astype(complex), b[:, None]):
            with self.assertRaises(ValueError):
                model.solve(v)
        for kw in (dict(maxiter=True), dict(maxiter=0), dict(rtol=np.nan)):
            with self.assertRaises(ValueError):
                model.solve(b, **kw)
        with self.assertRaises(ArithmeticError):
            model.solve(b, maxiter=1)
        with patch("nhp.fem.warp_static.cg", return_value=(1, 0.0, 1e-8)):
            with self.assertRaisesRegex(ArithmeticError, "true residual"):
                model.solve(b)
