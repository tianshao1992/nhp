"""H8/H20 element checks and shroud virtual work, without external mesh data."""

import unittest
from importlib.util import find_spec

import numpy as np

from nhp.models.ndcsi4 import ROT, assemble, connections, shroud_map, trace
from research.sector_mesh.h20 import assemble_h20


class ShroudTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem required")
    def test_solid_elements_reproduce_rigid_rotation_and_uniaxial_strain(self):
        cube = np.array(
            [
                [0.0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ]
        )
        edges = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ]
        quadratic = np.vstack((cube, cube[edges].mean(axis=1)))
        for build, x, young, rho in (
            (assemble, cube, 210e9, 7860.0),
            (assemble_h20, quadratic, 200e9, 7850.0),
        ):
            fe = build(x, np.arange(len(x))[None, :])
            self.assertAlmostEqual(fe.M.sum() / 3, rho)
            rotation = np.cross(x, [1.0, 2.0, 3.0]).ravel()
            self.assertLess(np.linalg.norm(fe.K @ rotation) / young, 1e-13)
            u = (x * [1.0, 0.0, 0.0]).ravel()
            self.assertAlmostEqual((u @ fe.K @ u) / young, 0.7 / (1.3 * 0.4))

    def test_rotated_pair_phase_and_virtual_work(self):
        pair = (np.array([0]), np.array([1]))
        t0, t1 = trace(3, [2], [pair])
        phase = 1.1
        t = t0.toarray() + np.exp(-1j * phase) * t1.toarray()
        np.testing.assert_allclose(t[3:6], np.exp(-1j * phase) * ROT)
        b = shroud_map(3, pair, phase)
        np.testing.assert_allclose(b @ t, 0, atol=1e-15)
        rng = np.random.default_rng(7)
        x = rng.normal(size=9) + 1j * rng.normal(size=9)
        f = rng.normal(size=3) + 1j * rng.normal(size=3)
        np.testing.assert_allclose(np.vdot(b @ x, f), np.vdot(x, b.conj().T @ f))

    def test_reject_repeated_neighbor(self):
        groups = {key: np.array([0, 1]) for key in ("LOW", "HIGH")}
        with self.assertRaises(ValueError):
            connections(np.zeros((2, 3)), groups)
