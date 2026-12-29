"""Cross-check pointwise event correction and complex refactorization on manufactured data."""

import os
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from nhp import HBConfig
from nhp.fem import pardiso_sequence
from nhp.forces import Gap
from nhp.harmonic import newton_seed, refine_reaction, solve_receptance


class MergedSolverPaths(unittest.TestCase):
    @unittest.skipUnless(os.getenv("MKL_RT"), "Set MKL_RT to test oneMKL PARDISO")
    def test_transpose_and_adjoint_reset_across_duplicate_csr_updates(self):
        # A damped rotor. At rest N, T and H agree, so also check two nonzero frequencies.
        mass = np.diag([1.0, 1.1, 1.2])
        stiffness = np.array([[9.0, -2.0, 0.0], [-2.0, 7.0, -1.0], [0.0, -1.0, 4.0]])
        gyro = 0.35 * np.array([[0, 1, -0.15], [-1, 0, 0.45], [0.15, -0.45, 0]])
        damping = 0.03 * mass + 0.002 * stiffness + gyro
        x = np.array([[1 + 0.5j, -0.1 + 0.7j], [0.5 - 0.2j, 1 + 0.1j], [-0.3 + 0.1j, 0.6 - 0.8j]])
        matrices = [stiffness - w * w * mass + 1j * w * damping for w in (0.0, 1.75, 3.0)]
        cols = np.array([2, 0, 1, 2, 0, 1], dtype=np.int32)

        def split(a):
            # Explicit zero entries keep the pattern fixed at rest.
            return csr_matrix(
                ((a[:, cols] / 2).ravel(), np.tile(cols, 3), [0, 6, 12, 18]), shape=a.shape
            )

        inputs = [split(a) for a in matrices]
        with pardiso_sequence(inputs[0], threads=1) as solve:
            for i, (a, source) in enumerate(zip(matrices, inputs, strict=True)):
                if i:
                    solve.refactor(source)
                operators = {"N": a, "T": a.T, "H": a.conj().T}
                for mode in "NTNHNH":
                    rhs = operators[mode] @ x
                    out = solve(rhs.copy()) if mode == "N" else solve(rhs.copy(), trans=mode)
                    np.testing.assert_allclose(out, x, rtol=0, atol=1e-12)
                    for name, op in operators.items():
                        errors = np.linalg.norm(op @ out - rhs, axis=0) / np.linalg.norm(
                            rhs, axis=0
                        )
                        if i and mode != name:
                            self.assertGreater(errors.max(), 1e-4)
                        else:
                            self.assertLess(errors.max(), 1e-12)
        for a, source in zip(matrices, inputs, strict=True):
            np.testing.assert_array_equal(source.indices, np.tile(cols, 3))
            np.testing.assert_array_equal(source.indptr, [0, 6, 12, 18])
            np.testing.assert_array_equal(source.data, (a[:, cols] / 2).ravel())

    def test_event_gap_predictor_krylov_and_force_correction_recover_the_same_pulse(self):
        # The narrower pulse falls entirely between the H3 grid points.
        for h, c in ((3, 0.995), (7, 0.4)):
            with self.subTest(h=h, clearance=c):
                phase, k = 0.19, 1.5
                cfg = HBConfig(h, 4 * (h + 1), "analytic")
                a = np.arccos(c)
                j = np.arange(h + 1)
                if h == 3:
                    angles = 2 * np.pi * np.arange(cfg.samples) / cfg.samples + phase
                    self.assertLess(np.cos(angles).max(), c)

                # Integrate k [cos(theta+phase)-c]_+ on [-a,a] in shifted phase.
                def moment(n):
                    return a * np.sinc(n * a / np.pi)

                f = (
                    k
                    / np.pi
                    * (moment(j - 1) + moment(j + 1) - 2 * c * moment(j))
                    * np.exp(1j * j * phase)
                )
                f[0] *= 0.5
                self.assertGreater(f[0].real, 0)
                d = np.zeros_like(f)
                d[1] = np.exp(1j * phase)
                G = 1 / (4 - 0.26 * j**2 + 0.2j * j)
                g = d + G * f
                args = G[:, None, None], g[:, None], Gap([0], c, k, integration="event"), cfg
                start = 0.96 * d[:, None] * np.exp(0.018j)
                predicted = newton_seed(*args, start)

                def check(x, reaction):
                    err = abs(x[:, 0] - d)
                    self.assertLess(err.max(), 2e-9)
                    np.testing.assert_allclose(reaction[:, 0], f, atol=2e-9, rtol=0)
                    np.testing.assert_allclose(x[:, 0] + G * reaction[:, 0], g, atol=2e-9, rtol=0)
                    # Outside the two crossing windows the sign is fixed, inside each
                    # window the slope has fixed sign. No additional impacts can hide.
                    self.assertLess(err.sum(), min(np.cos(a / 2) - c, c - np.cos(1.5 * a)))
                    self.assertLess(j @ err, min(np.sin(a / 2), np.sin(1.5 * a)))

                for seed in (g[:, None], start, predicted):
                    for order in (None, 2):
                        x, r = solve_receptance(
                            *args, initial=seed.copy(), max_err=1e-11, krylov_order=order
                        )
                        check(x, r)
                r = r.copy()
                r[1] += 1e-6 * np.exp(1j * phase)
                check(*refine_reaction(*args, r, force_tol=1e-10, motion_tol=1e-10))
