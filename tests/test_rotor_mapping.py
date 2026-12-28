"""无需厂商文件 / Pressure interpolation and Q8 work identities."""

import unittest

import numpy as np
from scipy import sparse

from research.mistuning import rotor_controls, rotor_transfer
from research.mistuning import rotor_mapping as rm
from research.mistuning.reduction import Sector


class TransferTests(unittest.TestCase):
    def test_affine_and_uncovered(self):
        # Planar affine field. Orthogonal projection removes the normal offset.
        points = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1]])
        q = np.array([[0.3, 0.4, 1.02], [0.7, 0.6, 1], [0, 0, 1]])
        a = rm.interpolation(points, q)
        p = np.array([3, 4 + 2j, 5])
        np.testing.assert_allclose(a @ p, [4.1 + 0.6j, 0, 3])
        np.testing.assert_allclose(a @ np.ones(3), [1, 0, 1])
        self.assertEqual(rm.interpolation(points * [1, 0, 1], q).nnz, 0)

    def test_staged_matches_complete_search(self):
        rng = np.random.default_rng(45)
        src = rng.uniform(size=(50, 3))
        pts = rng.uniform(size=(90, 3))
        src[:, 2] = pts[:, 2] = 0
        a = rm.interpolation(src, pts)
        b = rm.interpolation(src, pts, staged=False)
        np.testing.assert_allclose(a.toarray(), b.toarray(), atol=1e-13)
        ok = a.getnnz(1) > 0
        self.assertTrue(np.any(ok) and np.any(~ok))
        np.testing.assert_allclose((a @ src)[ok], pts[ok], atol=1e-13)

    def test_virtual_work(self):
        x = np.array(
            [[0, 0, 1], [2, 0, 1], [2, 2, 1], [0, 2, 1], [1, 0, 1], [2, 1, 1], [1, 2, 1], [0, 1, 1]]
        )
        q, f = rm.panels(x, np.arange(8)[None])
        np.testing.assert_allclose(q, [[1, 1, 1]])
        force = (f @ np.array([3 - 2j])).reshape(8, 3)
        np.testing.assert_allclose(force.sum(0), [0, 0, -12 + 8j], atol=1e-13)
        np.testing.assert_allclose(np.cross(x, force).sum(0), [-12 + 8j, 12 - 8j, 0], atol=1e-13)
        np.testing.assert_allclose(force[:, 2], np.repeat([1, -4], 4) * (1 - 2j / 3))
        with self.assertRaises(ValueError):
            rm.panels(x * 0, np.arange(8)[None])

    def test_invalid_cloud(self):
        for src in (np.zeros((2, 3)), np.zeros((3, 2)), np.full((4, 3), np.nan)):
            with self.assertRaises(ValueError):
                rm.interpolation(src, np.zeros((1, 3)))

    def test_rotating_direction(self):
        # No disk mass or axial load stiffness belongs in the variation.
        mass = sparse.diags(np.repeat([2.0, 0.0], 3), format="csr")
        k = sparse.diags(np.repeat(50.0, 6), format="csr")
        direction = rotor_transfer.blade_perturbation(k, mass, 3.0)
        np.testing.assert_allclose(direction.diagonal(), [32, 32, 50, 50, 50, 50])
        np.testing.assert_array_equal(k.diagonal(), [50] * 6)
        for rate in [0.0, -3.0]:
            check = rotor_transfer.blade_perturbation(k, mass, rate)
            np.testing.assert_array_equal(check.toarray(), (k if not rate else direction).toarray())
        with self.assertRaises(ValueError):
            rotor_transfer.blade_perturbation(k, mass, np.nan)

    def test_moving_root_work_and_static_limit(self):
        # Three internal modes. The omitted one must give no CMM energy.
        inside, root = np.arange(3), np.array([3])
        k = np.diag([3.0, 8.0, 15.0, 10.0])
        k[:3, 3] = k[3, :3] = [1.5, 2.0, 3.0]
        mass = sparse.diags([1.0, 2.0, 3.0, 1.0], format="csr")
        stiffness = sparse.csr_matrix(k)
        modes = rotor_controls.component_modes(stiffness, mass, inside, root, "scipy")
        lam, coords, schur = modes
        np.testing.assert_allclose(lam, [3, 4])
        motion = np.array([-0.5, -0.25, -0.2, 1])
        np.testing.assert_allclose(coords @ motion, 0, atol=1e-14)
        np.testing.assert_allclose(schur, [[motion @ k @ motion]])
        tr = sparse.eye(4, format="csr")
        part = Sector(stiffness, mass, stiffness, tr, tr * 0, np.zeros(4), 0)
        basis = np.stack(
            [np.column_stack((motion + 1j * np.eye(4)[j], np.eye(4)[2])) for j in range(2)]
        )
        energy = rotor_controls.cmm_energy(part, basis, root, modes)
        retained = np.column_stack(basis[:, :, 0])
        np.testing.assert_allclose(energy[::2, ::2], retained.conj().T @ k @ retained)
        np.testing.assert_allclose(energy[1::2], 0, atol=1e-13)
