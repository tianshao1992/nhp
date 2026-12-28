"""TD-45 quadrature and MPC controls. A full single-sector replay is opt-in."""

import os
import unittest
from importlib.util import find_spec
from itertools import product
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh

from research.full_annulus import td45
from research.mistuning import prestress, rotor67, rotor_steady, spin_batch
from research.mistuning import td45_quadrature as quad
from research.mistuning.rotor_tie import solid_interpolation

MAT = dict(young=220e9, poisson=0.3)


class RotorSteadyTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("skfem"), "H20 requires scikit-fem")
    def test_brick_cube_moments(self):
        from skfem import ElementHexS2

        values, grad, weights = quad.brick_rule()
        xyz = ElementHexS2().doflocs
        self.assertEqual(len(weights), 14)
        cells = np.argsort(quad.HEX)[None, :]
        self.assertEqual(next(quad.auto_groups(xyz, cells))[1].shape, (1, 8, 20, 3))
        self.assertEqual(next(quad.groups(xyz, cells))[1].shape, (1, 14, 20, 3))
        points = values @ xyz
        np.testing.assert_allclose(xyz.T @ grad, np.broadcast_to(np.eye(3), (14, 3, 3)), atol=1e-13)
        for powers in product(range(6), repeat=3):
            if sum(powers) <= 5:
                moment = weights @ np.prod(points**powers, axis=1)
                self.assertAlmostEqual(moment, 1 / np.prod(np.array(powers) + 1), places=13)

    def test_wedge_affine_mass_and_hydrostatic_energy(self):
        corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]])
        edges = np.array([[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3], [0, 3], [1, 4], [2, 5]])
        x = np.vstack([corners, corners[edges].mean(axis=1)])
        np.testing.assert_allclose([quad.prism(p) for p in x], np.eye(15), atol=1e-14)
        conn = np.array([[0, 1, 2, 2, 3, 4, 5, 5, 6, 7, 2, 8, 9, 10, 5, 11, 12, 13, 14, 14]])
        mass = quad.mass(x, conn, 7840)
        self.assertAlmostEqual(mass.sum() / 3, 3920, places=10)
        groups = list(quad.groups(x, conn))
        self.assertEqual(groups[0][1].shape, (1, 9, 15, 3))
        expected = 3 * MAT["young"] / (1 - 2 * MAT["poisson"]) * 0.5
        for law in ("green", "log"):
            k, f = spin_batch.Tangent(x, conn, law=law, quadrature=quad.groups, **MAT)(
                np.zeros_like(x)
            )
            self.assertAlmostEqual(x.ravel() @ (k @ x.ravel()) / expected, 1.0, places=11)
            self.assertLess(np.linalg.norm(f), 1e-8)
        conn[0, 19] = 13
        with self.assertRaisesRegex(ValueError, "W15"):
            quad.mass(x, conn, 7840)

    @unittest.skipUnless(find_spec("skfem"), "H20 requires scikit-fem")
    def test_off_surface_force_and_moment(self):
        from skfem import ElementHexS2

        x = ElementHexS2().doflocs
        cells = np.argsort(quad.HEX)[None, :]
        face = cells[:, [4, 5, 6, 7, 12, 13, 14, 15]]
        points = np.array([[0.13, 0.22, 1.08], [0.7, 0.45, 0.93]])
        loads = np.array([[3.0, 1.0, 4.0], [-1.0, -2.0, 3.0]])
        nodes, weights = solid_interpolation(points, x, cells, face)
        force = loads[:, None, :] * weights[..., None]
        np.testing.assert_allclose(force.sum(axis=1), loads, atol=1e-13)
        moment = np.cross(x[nodes], force).sum(axis=1)
        np.testing.assert_allclose(moment, np.cross(points, loads), atol=1e-13)
        # Merely evaluating at the projected point erases the physical moment arm.
        _, _, _, _, q8 = td45.project(points, x[face], weights=True)
        projected = q8 @ x[face[0]]
        self.assertGreater(np.linalg.norm(np.cross(projected, loads) - moment), 0.1)
        with self.assertRaisesRegex(ValueError, "Excessive"):
            solid_interpolation(points + [0, 0, 0.4], x, cells, face)

    @unittest.skipUnless(
        os.environ.get("NHP_TD45_STEADY") == "1",
        "enable single-sector replay with NHP_TD45_STEADY=1",
    )
    def test_sector_closure_and_first_eo2(self):
        path = Path(os.getenv("NHP_TD45", td45.DEFAULT))
        solver = os.getenv("NHP_TD45_SOLVER", "scipy")
        part, delta, state = rotor_steady.operating_point(
            path, solver=solver, auto=True, return_state=True
        )
        x, cells, *_ = rotor67.inputs(path)
        disk = spin_batch.Tangent(x, cells[1140:], law="log", quadrature=quad.auto_groups, **MAT)
        kd, _ = disk(state.displacement, 28 * 1.2e-5)
        soft = 1680.0**2 * part.m @ sparse.diags(np.tile([1.0, 1.0, 0.0], len(x)))
        self.assertLess(
            sparse.linalg.norm(part.k + soft - kd - part.blade) / sparse.linalg.norm(part.k), 1e-12
        )
        self.assertLess(state.history[-1][-1], 1e-8)
        t = part.trace(-2, len(delta))
        k, m = (t.conj().T @ a @ t for a in (part.k, part.m))
        with prestress.factor(k, solver) as solve:
            inverse = LinearOperator(k.shape, matvec=solve, dtype=k.dtype)
            lam, v = eigsh(
                k,
                M=m,
                OPinv=inverse,
                k=1,
                sigma=0,
                tol=1e-10,
                v0=np.random.default_rng(10).normal(size=k.shape[0]),
            )
        r = np.linalg.norm(k @ v - (m @ v) * lam) / np.linalg.norm(k @ v)
        self.assertLess(r, 1e-6)
        # Regression for this candidate model, not an assertion about vendor output.
        self.assertAlmostEqual(np.sqrt(lam[0]) / (2 * np.pi), 522.69443, delta=0.002)
