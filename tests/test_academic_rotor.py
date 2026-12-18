"""Small synthetic checks for T4 elements and the annulus. No public data required."""

import unittest

import numpy as np
from scipy import sparse

from research.full_annulus.assembly import (
    blocks,
    cyclic,
    face_weights,
    interface,
    ring,
    tetrahedra,
)


class AcademicRotorTests(unittest.TestCase):
    def test_tetrahedron_rigid_motion_and_uniform_strain(self):
        x = np.vstack((np.zeros(3), np.eye(3)))
        cell = np.array([[0, 1, 2, 3]])
        sector = tetrahedra(x, cell, young=10, poisson=0.25, density=6)
        self.assertAlmostEqual(sector.M.sum() / 3, 1)
        np.testing.assert_allclose(sector.K.toarray(), sector.K.toarray().T)
        for axis in np.eye(3):
            u = np.cross(axis, x) + axis
            np.testing.assert_allclose(sector.K @ u.ravel(), 0, atol=1e-14)
        # Uniaxial strain and simple shear: u^T K u = (lambda+2mu) V or mu V.
        for axis, modulus in [(0, 12), (1, 4)]:
            u = np.zeros_like(x)
            u[:, axis] = x[:, 0]
            self.assertAlmostEqual(u.ravel() @ sector.K @ u.ravel(), modulus / 6)
        with self.assertRaises(ValueError):
            tetrahedra(x, cell[:, [0, 2, 1, 3]], young=10, poisson=0.25, density=6)

    def test_nonmatching_trace_reproduces_affine_fields(self):
        rz = np.array([[1, 0], [2, 0], [2, 1], [1, 1], [1.7, 0.4], [1.3, 0.6], [2.1, 1]])
        triangles = np.array([[0, 1, 2], [2, 3, 0]])
        w = face_weights(rz, triangles, [4, 5])
        field = 1 + 2 * rz[:, 0] - 4 * rz[:, 1]
        np.testing.assert_allclose(w @ field, field[[4, 5]])
        with self.assertRaises(ValueError):
            face_weights(rz, triangles, [6])

    def test_rotated_displacements_and_clamped_edge(self):
        # Slave is the rotated image of the interior point (r,z)=(1.5,0.25).
        x = np.array([[1, 0, 0], [2, 0, 0], [1, 0, 1], [0, 1.5, 0.25]])
        free, t0, t1 = interface(
            x, np.array([[0, 1, 2, 3]]), np.array([0]), np.array([1, 2]), np.array([3]), np.pi / 2
        )
        np.testing.assert_array_equal(free, [1, 2])
        q = np.array([2, 0, 1, 0, 4, 2])
        u = (t0 @ q + t1 @ q).reshape(-1, 3)
        np.testing.assert_allclose(u[0], 0)
        np.testing.assert_allclose(u[3], [-1, 1, 1])

    def test_full_ring_equals_direct_constrained_assembly(self):
        a = sparse.csr_matrix([[3, 1, 2], [1, 5, 0], [2, 0, 4]])
        t0 = sparse.csr_matrix([[1, 0], [0, 1], [0, 0]])
        t1 = sparse.csr_matrix([[0, 0], [0, 0], [0.25, 0.75]])
        pair = blocks(a, t0, t1)
        n = 5
        full = ring(*pair, n)
        q = np.arange(2 * n).reshape(n, 2)
        u = (t0 @ q.T + t1 @ np.roll(q, -1, axis=0).T).T
        self.assertAlmostEqual(q.ravel() @ full @ q.ravel(), np.sum(u * (a @ u.T).T))
        for j in range(n):
            phase = 2 * np.pi * j / n
            wave = np.exp(-1j * phase * np.arange(n))
            v = np.array([3.0, 2.0j])
            expected = np.kron(wave, cyclic(*pair, phase) @ v)
            np.testing.assert_allclose(full @ np.kron(wave, v), expected, atol=1e-13)
