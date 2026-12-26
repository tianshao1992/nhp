"""MAX stand. No network access during testing."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from research.sparse_solvers import max_stand as stand


class MaxStandTests(unittest.TestCase):
    def test_limits_and_integrity(self):
        for steps in (0, 361):
            with self.assertRaises(ValueError):
                next(stand.trace(steps))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            stand._check(next(iter(stand.FILES)), b"broken file")

    def test_contact_fluxes(self):
        # Disjoint ranges give different temperatures on opposite sides of each contact.
        y = tuple(np.arange(n, dtype=float) + 10 * i for i, n in enumerate((10, 30, 6, 23)))
        base, column, motor, shaft = stand._inputs(y)
        np.testing.assert_allclose(base, [10, -10] * 3 + [14000, 11000, 0, 34.05])
        np.testing.assert_allclose(column[:10], [10, -10] * 4 + [-11000, 34.05])
        np.testing.assert_allclose(motor[:5], [-14000, 34.05, 0, 0, 2800])
        self.assertAlmostEqual(motor[5], 6 * 143.70134698022508)
        np.testing.assert_allclose(shaft[[0, 1, 22]], [34.05, -motor[5], -motor[4]])
        self.assertFalse(column[10:].any() or shaft[2:22].any())

    def test_feedback_uses_the_previous_time_level(self):
        # One state per part. All temperature sensors read that state.
        eye = sparse.eye(1, format="csr")
        parts = []
        for i, n in enumerate((10, 30, 6, 23)):
            c = sparse.csr_matrix(np.ones((n, 1)))
            parts.append(stand._Part((i + 1) * eye, eye, c.T.tocsr(), c))
        with patch.object(stand, "_parts", return_value=parts):
            (t1, u1, y1, _), (t2, u2, y2, _) = stand.trace(2)
        self.assertEqual((t1, t2), (10, 20))
        for i, air in enumerate((9, 9, 1, 0)):
            self.assertEqual(np.flatnonzero(u1[i]).tolist(), [air])
            np.testing.assert_allclose(y1[i], 340.5 / (i + 1))
            np.testing.assert_allclose(y2[i], (y1[i] + 10 * u2[i].sum()) / (i + 1))
        self.assertAlmostEqual(u2[0][7], 1000 * (340.5 / 2 - 340.5))
        self.assertEqual(u2[0][7], -u2[1][8])

    def test_warmup_factor_reuse_and_full_trace_errors(self):
        a = sparse.csr_matrix([[2.0, -1.0], [-1.0, 3.0]])
        parts = []
        for i, n in enumerate((10, 30, 6, 23), 1):
            c = sparse.csr_matrix(np.tile([1.0, 0.0], (n, 1)))
            parts.append(stand._Part(i * a, sparse.eye(2), 1e-5 * c.T.tocsr(), c))
        with (
            patch.object(stand, "_parts", return_value=parts) as load,
            patch.object(stand, "write_csv") as save,
            patch.object(stand, "backend", wraps=stand.backend) as backend,
            patch.object(stand, "splu", wraps=stand.splu) as lu,
        ):
            rows = list(stand.bench(["CPU-J", "SuperLU"], steps=3, repeat=1, output=stand.FOLDER))
            self.assertEqual(load.call_count, 1)
            self.assertEqual(backend.call_count, 2 * 4)  # once per part per trial
            self.assertEqual(lu.call_count, 3 * 4)  # independent reference plus two trials
            reference = save.call_args.args[1]
            self.assertEqual([r["seconds"] for r in reference], [10, 20, 30])
            self.assertEqual(reference[0]["base_stand_w_m2"], 0)
            self.assertNotEqual(reference[1]["base_stand_w_m2"], 0)
            short = next(stand.bench(["CPU-J"], steps=3, repeat=1, maxiter=1))
        self.assertEqual([r["method"] for r in rows], ["CPU-J", "SuperLU", "SuperLU", "CPU-J"])
        self.assertEqual([r["trial"] for r in rows], [0, 0, 1, 1])
        for r in rows:
            self.assertTrue(r["passed"])
            self.assertLess(r["sensor_error_k"], 1e-12)
            self.assertLess(r["flux_error_w_m2"], 1e-12)
            self.assertAlmostEqual(r["sa1_air_k"], reference[-1]["sa1_air_k"])
            self.assertGreaterEqual(r["total_ms"], r["setup_ms"] + r["solve_ms"])
            self.assertEqual(r["iterations"], 24 if r["method"] == "CPU-J" else 0)
        self.assertFalse(short["passed"])
        self.assertEqual(short["capped"], 12)
        self.assertGreater(short["sensor_error_k"], 0)
        self.assertGreater(short["flux_error_w_m2"], 0)

    def test_checked_method_rejects_small_raw_but_large_scaled_residual(self):
        parts = []
        for n in (10, 30, 6, 23):
            lhs = sparse.csr_matrix([[1e12, 1e3], [1e3, 1.0]])
            c = sparse.csr_matrix(np.tile([1.0, 0.0], (n, 1)))
            parts.append(stand._Part(lhs, sparse.eye(2), c.T.tocsr(), c))
        with patch.object(stand, "_parts", return_value=parts):
            row = next(stand.bench(["CPU-Checked"], steps=1, repeat=1, maxiter=1))
        self.assertLess(row["residual"], row["rtol"])
        self.assertGreater(row["scaled_residual"], row["rtol"])
        self.assertFalse(row["passed"])

    @unittest.skipUnless(
        all((stand.FOLDER / name).is_file() for name in stand.FILES), "Optional MAX stand data"
    )
    def test_published_systems(self):
        first, second = stand.trace(2)
        self.assertLess(max(first[3], second[3]), 1e-11)
        for i, (name, a, b, c) in enumerate(stand.systems()):
            n = (25872, 39527, 13551, 4813)[i]
            self.assertEqual(name, f"max-sa{i + 1}")
            self.assertEqual((a.shape, b.shape), ((n, n), (n, 1)))
            self.assertEqual((a - a.T).nnz, 0)
            inv = 1 / a.diagonal()
            jacobi = LinearOperator(a.shape, matvec=lambda v: inv * v)
            x, info = cg(a, b[:, 0], M=jacobi, rtol=1e-12)
            self.assertEqual(info, 0)
            np.testing.assert_allclose(c @ x, first[2][i], rtol=1e-9, atol=1e-12)
        # Independent first-step port differences for the two base contacts.
        np.testing.assert_allclose(second[1][0][6:8], [1.6226396886, 8.4676755031], rtol=1e-9)
