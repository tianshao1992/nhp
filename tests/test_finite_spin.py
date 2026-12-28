"""Thermal free expansion, objectivity, Newton tangent and centrifugal equilibrium."""

import unittest
from importlib.util import find_spec

import numpy as np
from scipy import sparse

from research.mistuning.finite_spin import equilibrium, tangent
from research.mistuning.prestress import geometric
from research.sector_mesh.t10 import EDGES, assemble_t10

MATERIAL = dict(young=2e6, poisson=0.28)


def tetrahedron():
    x = np.vstack((np.zeros(3), np.eye(3)))
    x = np.vstack((x, x[EDGES].mean(axis=1)))
    return x, np.arange(10)[None, :]


class SpinTests(unittest.TestCase):
    def test_tangent_and_objectivity(self):
        x, c = tetrahedron()
        rng = np.random.default_rng(9)
        u = 0.03 * rng.normal(size=x.shape)
        p = rng.normal(size=x.shape)
        k, f = tangent(x, c, u, thermal=0.002, **MATERIAL)
        h = 1e-6
        hi = tangent(x, c, u + h * p, thermal=0.002, **MATERIAL)[1]
        lo = tangent(x, c, u - h * p, thermal=0.002, **MATERIAL)[1]
        np.testing.assert_allclose((hi - lo) / (2 * h), k @ p.ravel(), rtol=1e-8, atol=1e-4)
        np.testing.assert_allclose(k.toarray(), k.T.toarray(), atol=1e-9)
        # Total internal force and moment must vanish in the current geometry.
        np.testing.assert_allclose(f.reshape(-1, 3).sum(0), 0, atol=1e-9)
        np.testing.assert_allclose(np.cross(x + u, f.reshape(-1, 3)).sum(0), 0, atol=1e-9)
        rotation = np.array([[0.0, 1, 0], [-1.0, 0, 0], [0, 0, 1]])
        rotated = tangent(x, c, (x + u) @ rotation - x, thermal=0.002, **MATERIAL)[1]
        np.testing.assert_allclose(rotated.reshape(-1, 3), f.reshape(-1, 3) @ rotation, atol=1e-8)

    def test_thermal_and_reference_stiffness(self):
        x, c = tetrahedron()
        fe = assemble_t10(x, c, density=1.0, **MATERIAL)
        k, f = tangent(x, c, 0 * x, **MATERIAL)
        np.testing.assert_allclose(k.toarray(), fe.K.toarray(), atol=1e-9)
        np.testing.assert_allclose(f, 0, atol=1e-10)
        free = 0.0003
        _, f = tangent(x, c, x * (np.sqrt(1 + 2 * free) - 1), thermal=free, **MATERIAL)
        np.testing.assert_allclose(f, 0, atol=1e-9)
        with self.assertRaises(ValueError):
            tangent(x, c, -2 * x, **MATERIAL)

    def test_spin_balance_and_budget(self):
        x, c = tetrahedron()
        fe = assemble_t10(x, c, density=2.0, **MATERIAL)
        t = sparse.eye(x.size, format="csr")[:, np.repeat(x[:, 0] > 0, 3)]
        opts = dict(**MATERIAL, speed=20, thermal=0.0003, tol=1e-9)
        a = equilibrium(x, c, fe.M, t, steps=1, **opts)
        b = equilibrium(x, c, fe.M, t, steps=3, predictor=False, **opts)
        np.testing.assert_allclose(a.displacement, b.displacement, atol=1e-11)
        _, f = tangent(x, c, a.displacement, thermal=opts["thermal"], **MATERIAL)
        ext = fe.M @ ((x + a.displacement) * [400, 400, 0]).ravel()
        self.assertLess(np.linalg.norm(t.T @ (f - ext)) / np.linalg.norm(ext), 1e-8)
        with self.assertRaises(ArithmeticError):
            equilibrium(x, c, fe.M, t, limit=1, **opts)
        for bad in (dict(load=3), dict(load=1j * x), dict(axis=1.5), dict(steps=True)):
            with self.assertRaises(ValueError):
                equilibrium(x, c, fe.M, t, **opts, **bad)

    def test_initial_stress_uses_the_same_reference_rule(self):
        x, c = tetrahedron()
        k, _ = tangent(x, c, 0 * x, **MATERIAL)
        u = np.random.default_rng(8).normal(size=x.shape) * 1e-5
        kg, f = geometric(x, c, u, return_force=True, **MATERIAL)
        np.testing.assert_allclose(f.ravel(), k @ u.ravel(), atol=1e-10)
        np.testing.assert_allclose(kg.toarray(), kg.toarray().T, atol=1e-12)
        with self.assertRaises(ValueError):
            tangent(x, c - 1, u, **MATERIAL)
        with self.assertRaises(ValueError):
            tangent(x, c, u, young=1, poisson=0.5)

    @unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem required")
    def test_h20_reference_stiffness(self):
        from research.sector_mesh.h20 import assemble_h20

        cube = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ],
            float,
        )
        mids = (cube + cube[[1, 2, 3, 0, 5, 6, 7, 4]]) / 2
        x = np.vstack([cube, mids, cube[:4] + [0, 0, 0.5]])
        c = np.arange(20)[None, :]
        fe = assemble_h20(x, c, density=3.0, **MATERIAL)
        k, _ = tangent(x, c, 0 * x, **MATERIAL)
        np.testing.assert_allclose(fe.K.toarray(), k.toarray(), atol=1e-9)
        self.assertAlmostEqual(fe.M.sum() / 3, 3.0)
