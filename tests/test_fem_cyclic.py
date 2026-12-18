"""Mesh-independent checks on translational sector traces and complex wave phases."""

import unittest

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from nhp.fem.cyclic import blocks, cyclic, jump, match, ring, trace


class SectorTests(unittest.TestCase):
    def test_rotated_faces_clamp_and_project_virtual_work(self):
        rot = Rotation.from_rotvec([0.3, 0, -0.5]).as_matrix()
        frame = np.array([[0, 1, 0], [0, 0, 1]])
        low = np.array([[1, 0, 1], [2, 0, 0]])
        x = np.vstack((low, low[::-1] @ rot.T))
        high, distance = match(x, [0, 1], [2, 3], rot)
        np.testing.assert_array_equal(high, [3, 2])
        np.testing.assert_allclose(distance, 0, atol=1e-14)
        pair = ([0, 1], high)
        t0, t1 = trace(len(x), [0, 3], [pair], rot)
        phase = 1.4
        t = t0 + np.exp(-1j * phase) * t1
        b = jump(len(x), pair, phase, rot, frame)
        self.assertEqual(t.shape, (12, 3))
        np.testing.assert_allclose((b @ t).toarray(), 0, atol=1e-14)
        rng = np.random.default_rng(7)
        u = rng.normal(size=12) + 1j * rng.normal(size=12)
        f = rng.normal(size=4) + 1j * rng.normal(size=4)
        np.testing.assert_allclose(np.vdot(b @ u, f), np.vdot(u, b.conj().T @ f))

    def test_complex_sector_block_matches_full_ring(self):
        t0, t1 = trace(3, [], [([0], [2])], np.eye(3))
        rng = np.random.default_rng(4)
        b = rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9))
        k = sparse.csr_matrix(b.conj().T @ b)
        diag, forward = blocks(k, t0, t1)
        full = ring(diag, forward, 5)
        phase = 2 * np.pi / 5
        t = t0 + np.exp(-1j * phase) * t1
        local = cyclic(diag, forward, phase)
        np.testing.assert_allclose(local.toarray(), (t.conj().T @ k @ t).toarray(), atol=1e-13)
        wave = np.exp(-1j * phase * np.arange(5))
        v = rng.normal(size=6)
        np.testing.assert_allclose(full @ np.kron(wave, v), np.kron(wave, local @ v), atol=1e-13)

    def test_reject_invalid_pairings(self):
        for fixed, pair in (
            ([1], ([0], [1])),
            ([], ([0, 1], [2, 2])),
            ([], ([0, 1], [2])),
            ([], ([0, 1], [1, 2])),
            ([], ([-1], [1])),
            ([], ([0], [3])),
            ([], ([0.1], [1])),
        ):
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                trace(3, fixed, [pair], np.eye(3))
        with self.assertRaisesRegex(ValueError, "rotation"):
            trace(3, [], [([0], [1])], -np.eye(3))
