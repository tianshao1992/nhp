"""行波端口对照 / No external rotor files required for the sign and sampling checks."""

import unittest

import numpy as np
from scipy.sparse import eye, kron

from nhp.fem import FEMatrices
from nhp.fem.cyclic import cyclic, ring
from research.cuda_fem.harmonics import jump, reduced, response, sampling_check, transfer
from research.cuda_fem.run import ORDER
from research.full_annulus.academic import PITCH, SECTORS


class RotorHarmonicsTests(unittest.TestCase):
    def test_complex_wave_and_adjoint_virtual_work(self):
        # A nonsymmetric forward block distinguishes +m from −m.
        diag = eye(2) * 7
        off = kron(eye(1), [[-1.0, 0.35], [-0.1, -0.25]], format="csr")
        m = eye(2 * SECTORS)
        solve = reduced(FEMatrices(K=ring(diag, off, SECTORS), M=m, C=4 * m))
        u, t = np.array([1 + 0.5j, 2]), np.array([0.25, -0.2j])
        for h in (1, 5, 8, 9, 10):
            phase = h * ORDER * PITCH
            g, _ = solve(h, 0.7)
            k = cyclic(diag, off, phase).toarray()
            np.testing.assert_allclose(g, np.linalg.inv(k + (2.8j - 0.49) * np.eye(2)), atol=1e-13)
            b = jump(h)
            wave = np.exp(-1j * phase * np.arange(SECTORS))[:, None]
            forces = wave * (b.conj().T @ t)
            self.assertAlmostEqual(np.vdot(wave * u, forces) / SECTORS, np.vdot(b @ u, t))
        np.testing.assert_array_equal(jump(0), 0.0)
        np.testing.assert_array_equal(jump(9), 0.0)

    def test_sample_alignment_and_event_power_balance(self):
        m = eye(2 * SECTORS)
        fe = FEMatrices(M=m, K=0.85e6 * m, C=4 * m)
        grid = sampling_check(fe)
        self.assertGreater(grid[0]["error"], 1e-8)
        self.assertLess(max(r["error"] for r in grid[1:]), 1e-8)
        blocks = transfer(reduced(fe), 140, 11)
        u, d, t, values = response(blocks, 140, 11, mu=0.06)
        self.assertLess(values["work_defect"], 1e-8)
        self.assertGreater(values["loss_uJ"], 0.0)
        self.assertLess(abs(values["normal_work_uJ"]), 1e-10)
        self.assertGreater(values["open_fraction"], 0.0)
        np.testing.assert_allclose(u[[0, 9]], 0.0, atol=1e-12)
        np.testing.assert_allclose(d[[0, 9]], 0.0, atol=1e-12)
        self.assertGreater(t[0, 1].real, 0.0)
