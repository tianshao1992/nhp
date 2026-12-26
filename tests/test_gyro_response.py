"""Analytic detector phasors without external matrices or optional libraries."""

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from scipy import sparse

from research.sparse_solvers.gyro import sweep


def oscillators():
    k = np.array([2.0, 5.0, 8.0])
    w = 2 * np.pi * np.array([2384, 2000, 3000])
    aux = dict(
        M=sparse.diags(k / w**2),
        B=sparse.csr_matrix(np.ones((3, 1))),
        C=sparse.csr_matrix([[0, 0, 1], [1, 0, 0]]),
        cname=["third", "first"],
    )
    return dict(A=sparse.diags(k), aux=aux)


class GyroTests(unittest.TestCase):
    def test_force_damping_phase_and_channel_order(self):
        direct, iterative = sweep(oscillators(), hz=[2384])
        for row in (direct, iterative):
            self.assertTrue(row["passed"])
            self.assertEqual(row["channel"], "first")
            amplitude = 0.055e-6 / (2 * np.pi * 2384 * 1e-6 * 2)
            self.assertAlmostEqual(row["first_amplitude"] / amplitude, 1.0, places=10)
            self.assertAlmostEqual(row["phase_deg"], -90.0)
            self.assertLess(row["output_error"], 1e-10)
            self.assertLess(abs(row["phase_error_deg"]), 1e-8)

    def test_limit_checks_physical_residual(self):
        direct, iterative = sweep(oscillators(), hz=[2384], maxiter=1)
        self.assertTrue(direct["passed"])
        self.assertFalse(iterative["passed"])
        self.assertEqual(iterative["steps"], 1)
        self.assertEqual(iterative["info"], 1)
        self.assertGreater(iterative["residual"], 0.1)

    def test_one_real_factor_per_sweep(self):
        blocks = []

        @contextmanager
        def real_factor(k, width, method):
            def solve(b):
                self.assertEqual(b.shape, (3, 2))
                self.assertTrue(np.isrealobj(b))
                blocks.append(b)
                return b / k.diagonal()[:, None]

            yield solve, True

        with patch("research.sparse_solvers.gyro.backend", side_effect=real_factor) as factor:
            rows = list(sweep(oscillators(), hz=[2200, 2384]))
        factor.assert_called_once()
        self.assertTrue(any(b[:, 1].any() for b in blocks))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["passed"] for r in rows))
        self.assertEqual(rows[-1]["setup_ms"], 0)
