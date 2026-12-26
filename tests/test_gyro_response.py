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

    def test_symbolic_analysis_and_release_counts(self):
        events = []

        @contextmanager
        def sequence(d, threads):
            self.assertEqual(threads, 8)
            events.append("analyze")

            def solve(b):
                events.append("solve")
                return np.linalg.solve(d.toarray(), b)

            def refactor(matrix):
                nonlocal d
                d = matrix
                events.append("update")

            solve.refactor = refactor
            try:
                yield solve
            finally:
                events.append("release")

        with patch("research.sparse_solvers.gyro.pardiso_sequence", sequence):
            rows = list(sweep(oscillators(), ("Fresh-8", "Reuse-8"), hz=[2200, 2384]))
        expected = ["analyze", "solve", "release"] * 2
        self.assertEqual(events, expected + ["analyze", "solve", "update", "solve", "release"])
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(r["passed"] and r["output_error"] < 1e-12 for r in rows))

    def test_reject_zero_reference_channels(self):
        model = oscillators()
        model["aux"]["C"] *= 0
        with self.assertRaisesRegex(ArithmeticError, "detector"):
            list(sweep(model))

    def test_one_anchor_with_complex_load_scaling_and_exhausted_basis(self):
        @contextmanager
        def sequence(d, threads):
            self.assertTrue(np.iscomplexobj(d))
            yield lambda r: np.linalg.solve(d.toarray(), r)

        with patch("research.sparse_solvers.gyro.pardiso_sequence", side_effect=sequence) as factor:
            rows = list(sweep(oscillators(), ["Shifted-8"], hz=[1800, 2384, 2398.8]))
            factor.assert_called_once()
            self.assertEqual(sum(r["steps"] for r in rows[3:]), rows[-1]["basis_size"])
            self.assertTrue(all(r["passed"] and r["output_error"] < 1e-10 for r in rows))
            short = list(sweep(oscillators(), ["Shifted-8"], hz=[1800, 2384], maxiter=1))
            self.assertTrue(short[-2]["passed"])
            self.assertFalse(short[-1]["passed"])
            self.assertEqual(short[-1]["info"], 1)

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
