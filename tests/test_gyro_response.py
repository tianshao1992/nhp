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


def weak_detector():
    w = 2 * np.pi * 1800
    aux = dict(
        M=sparse.diags([0.125, 1.0]) / w**2,
        B=sparse.csr_matrix([[1.0], [1e-9]]),
        C=sparse.csr_matrix([[0.0, 1.0]]),
        cname=["weak"],
    )
    return dict(A=sparse.eye(2, format="csr"), aux=aux)


class GyroTests(unittest.TestCase):
    def test_small_load_at_resonance_requires_an_independent_detector_check(self):
        # At resonance the second oscillator sees only stiffness damping.
        # A tiny second force lets GMRES stop with almost no detector response.
        w = 2 * np.pi * 1800
        model = weak_detector()
        reference, loose = sweep(model, hz=[1800])
        expected = 0.055e-6 * 1e-9 / (w * 1e-6)
        self.assertAlmostEqual(reference["amplitude"] / expected, 1.0, places=12)
        self.assertEqual(loose["info"], 0)
        self.assertTrue(loose["balance_passed"])
        self.assertLess(loose["forward"], loose["response_rtol"])
        self.assertGreater(loose["output_error"], 0.99)
        self.assertFalse(loose["response_passed"])
        self.assertFalse(loose["passed"])
        _, tight = sweep(model, hz=[1800], rtol=1e-12, response_rtol=1e-10)
        self.assertTrue(tight["passed"])
        self.assertEqual(tight["response_rtol"], 1e-10)
        self.assertAlmostEqual(tight["amplitude"] / expected, 1.0, places=10)

    def test_batch_shares_later_directions_before_checking_weak_detector(self):
        hz = [1800, 5100, 1800]
        rows = list(sweep(weak_detector(), ["Static-SuperLU", "Batch-SuperLU"], hz, block=2))
        direct, single, batch = rows[:3], rows[3:6], rows[6:]
        self.assertTrue(single[0]["balance_passed"])
        self.assertFalse(single[0]["passed"])
        self.assertGreater(single[0]["output_error"], 0.99)
        self.assertEqual([r["steps"] for r in single], [1, 1, 0])
        self.assertEqual([r["steps"] for r in batch], [2, 0, 0])
        self.assertEqual([r["block_start"] for r in batch], [True, False, True])
        self.assertEqual([r["hz"] for r in batch], hz)
        for point, reference in zip(batch, direct, strict=True):
            self.assertEqual(point["field_dimension"], 2)
            self.assertEqual(point["block"], 2)
            self.assertTrue(point["passed"])
            self.assertLess(point["output_error"], 1e-11)
            self.assertAlmostEqual(point["amplitude"] / reference["amplitude"], 1, places=11)
        # A block of one cannot borrow the next frequency's direction.
        narrow = list(sweep(weak_detector(), ["Batch-SuperLU"], hz, block=1))
        self.assertFalse(narrow[3]["passed"])

    def test_batch_counts_backsolves_even_if_the_first_field_uses_a_prefix(self):
        calls = []

        @contextmanager
        def factor(*args):
            def inverse(q):
                calls.append(1)
                return q if len(calls) == 1 else 1.01 * q

            yield inverse, False

        p = weak_detector()
        p["aux"]["M"] = sparse.diags([0.125, 1.0]) / (2 * np.pi) ** 2
        hz = [np.sqrt(1 / 1.01 - 1e-9), np.sqrt(8), np.sqrt(8)]
        with patch("research.sparse_solvers.gyro.backend", factor):
            batch = list(sweep(p, ["Batch-SuperLU"], hz))[3:]
        self.assertEqual(len(calls), 2)
        self.assertEqual([r["steps"] for r in batch], [2, 0, 0])
        self.assertEqual([r["basis_size"] for r in batch], [2, 2, 2])
        self.assertEqual([r["field_dimension"] for r in batch], [1, 2, 2])
        self.assertTrue(batch[0]["balance_passed"])
        self.assertFalse(batch[0]["response_passed"])

    def test_batch_limits_and_device_routing(self):
        for bad in (0, -1, False, 1.5):
            with self.assertRaisesRegex(ValueError, "block"):
                list(sweep(oscillators(), ["Batch-SuperLU"], block=bad))
        with self.assertRaisesRegex(ValueError, "cuda_replay"):
            list(sweep(oscillators(), ["SuperLU"], cuda_replay=True))
        # Here replay is unnecessary. A requested screen must not be counted as used.
        rows = list(
            sweep(
                oscillators(), ["SuperLU", "Batch-SuperLU"], hz=[2384], maxiter=1, cuda_replay=True
            )
        )
        self.assertEqual([r["cuda_replay"] for r in rows], [False, False, True])
        self.assertEqual([r["cuda_checks"] for r in rows], [0, 0, 0])
        self.assertFalse(rows[-1]["passed"])
        self.assertEqual(rows[-1]["info"], 1)

    def test_unsuccessful_solver_status_can_never_pass(self):
        def stopped(d, b, *_):
            return np.linalg.solve(d.toarray(), b), 3, 3

        with patch("research.sparse_solvers.gyro._gmres", stopped):
            _, row = sweep(oscillators(), hz=[2384])
        self.assertTrue(row["balance_passed"] and row["response_passed"])
        self.assertEqual(row["info"], 3)
        self.assertFalse(row["passed"])
        for invalid in (0, -1, 1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "response_rtol"):
                list(sweep(oscillators(), response_rtol=invalid))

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

    def test_static_anchor_reuses_one_real_rhs_and_keeps_frequency_order(self):
        calls = []

        @contextmanager
        def backend(matrix, width, name):
            self.assertEqual((width, name), (1, "cuDSS"))
            self.assertTrue(np.isrealobj(matrix.data))

            def solve(v):
                self.assertEqual(v.shape, (3,))
                self.assertTrue(np.isrealobj(v))
                calls.append(1)
                return v / matrix.diagonal()

            yield solve, True

        hz = [2384, 1800, 2384]
        with patch("research.sparse_solvers.gyro.backend", side_effect=backend) as factor:
            rows = list(sweep(oscillators(), ["Static-cuDSS"], hz=hz))[len(hz) :]
        factor.assert_called_once()
        self.assertEqual([r["hz"] for r in rows], hz)
        self.assertEqual(sum(r["steps"] for r in rows), len(calls))
        self.assertEqual(rows[-1]["basis_size"], len(calls))
        self.assertEqual(rows[-1]["steps"], 0)
        self.assertTrue(all(r["method"] == "Static-cuDSS" for r in rows))
        for row in rows:
            self.assertTrue(row["passed"])
            self.assertEqual(row["basis_bytes"], 8 * 3 * (2 * 3 + 1))
            self.assertLess(row["shifted_residual"], row["rtol"])
            self.assertLess(row["output_error"], 1e-11)
        self.assertAlmostEqual(rows[-1]["phase_deg"], -90.0)

    def test_static_superlu_reports_a_short_basis_and_retains_real_reference(self):
        model = oscillators()
        for limit, passed in ((1, False), (3, True)):
            direct, static = sweep(model, ["Static-SuperLU"], hz=[2384], maxiter=limit)
            self.assertEqual(static["passed"], passed)
            self.assertEqual(static["info"], int(not passed))
            self.assertEqual(static["basis_size"], limit)
            self.assertEqual(static["basis_bytes"], 8 * 3 * (2 * limit + 1))
            self.assertIsNone(direct["basis_bytes"])
            self.assertIsNone(direct["shifted_residual"])
            self.assertTrue(direct["passed"])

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
