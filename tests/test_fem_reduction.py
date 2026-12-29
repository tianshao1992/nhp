"""Craig–Bampton truncation and dynamic constraint checks, no external data required."""

import unittest
from fractions import Fraction
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import csr_matrix, diags

from nhp.fem import FEMatrices, craig_bampton
from nhp.fem.reduction import _balance

CUDA = find_spec("nvmath") and find_spec("cupy")


class ReductionTests(unittest.TestCase):
    def setUp(self):
        self.fe = FEMatrices(
            M=diags(np.arange(1.0, 8.0)),
            K=diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(7, 7)),
        )

    def test_noncontiguous_boundary_and_mass_orthogonality(self):
        v, f, stats = craig_bampton(self.fe, [5, 1], 2)
        np.testing.assert_array_equal(v[[5, 1]], np.eye(2, 4))
        i = [0, 2, 3, 4, 6]
        k = self.fe.K.toarray()[np.ix_(i, i)]
        m = self.fe.M.toarray()[np.ix_(i, i)]
        lam = eigh(k, m, eigvals_only=True)
        np.testing.assert_allclose((2 * np.pi * f) ** 2, lam[:2])
        np.testing.assert_allclose(k @ v[i, :2], -self.fe.K[i][:, [5, 1]].toarray(), atol=1e-14)
        self.assertLess(stats["modal_residual"], 1e-10)
        np.testing.assert_allclose(self.fe.project(v).M.toarray()[2:, 2:], np.eye(2), atol=1e-13)

    def test_enrichment_contains_dynamic_constraint_derivative(self):
        v, _, _ = craig_bampton(self.fe, [6], 1, enrich=True)
        self.assertEqual(v.shape, (7, 3))
        k, m = self.fe.K.toarray(), self.fe.M.toarray()
        exact = np.linalg.solve(k[:6, :6], (m @ v[:, 0])[:6])
        span = v[:6, 1:]
        np.testing.assert_allclose(span @ (span.T @ m[:6, :6] @ exact), exact, atol=1e-13)

    def test_invalid_boundary_and_redundant_correction(self):
        for boundary in ([], [0, 0], [-1], [7], [0.5]):
            with self.assertRaises(ValueError):
                craig_bampton(self.fe, boundary, 1)
        a = FEMatrices(M=np.eye(4), K=np.diag([1.0, 2.0, 3.0, 4.0]))
        v, _, _ = craig_bampton(a, [0], 1, enrich=True)
        self.assertEqual(v.shape, (4, 2))

    def test_keep_weak_but_independent_constraint_corrections(self):
        k = np.diag([5.0, 5, 1, 2, 3, 4])
        k[0, 3] = k[3, 0] = 0.5
        for coupling in (1e-8, 1e-180, 1e-300):
            k[1, 4] = k[4, 1] = coupling
            fe = FEMatrices(M=np.eye(6), K=k)
            v, _, stats = craig_bampton(fe, [0, 1], 1, enrich=True)
            self.assertEqual(v.shape, (6, 5))
            basis = v[2:, 2:]
            np.testing.assert_allclose(basis @ basis.T, np.diag([1, 1, 1, 0]), atol=1e-12)
            self.assertLess(stats["correction_residual"], 1e-13)
            # Differentiate the interior displacement with respect to frequency squared.
            derivative = np.linalg.solve(k[2:, 2:], v[2:, 1] / coupling)
            np.testing.assert_allclose(derivative, [0, 0, -1 / 9, 0], atol=1e-15)
            np.testing.assert_allclose(basis @ (basis.T @ derivative), derivative, atol=1e-14)

    def test_column_residual_detects_missing_load_and_zero_rhs(self):
        rhs = np.diag([0.0, 1e-300, 1e200])
        k = csr_matrix(np.eye(3))
        self.assertEqual(_balance(k, rhs, rhs, 1e-8), 0)
        for j in (1, 2):
            lhs = rhs.copy()
            lhs[:, j] = 0
            self.assertEqual(_balance(k, lhs, rhs, 1e-8), 1)
        lhs = rhs.copy()
        lhs[0, 0] = 1e-300
        self.assertEqual(_balance(k, lhs, rhs, 1e-8), np.inf)

    def test_interface_balance_survives_cancellation_in_large_spring_pair(self):
        s = 10_000_000
        k = [[2, -1, 0], [-1, s + 1, -s], [0, -s, s + 1]]
        v, _, stats = craig_bampton(FEMatrices(K=k, M=np.eye(3)), [0], 1)
        x, y = map(Fraction, v[1:, 0])
        exact = np.hypot(float(x + s * (x - y) - 1), float(y - s * (x - y)))
        self.assertLess(exact, 1e-8)
        self.assertAlmostEqual(stats["static_residual"] / exact, 1.0, places=13)

    def test_unattainable_binary64_static_and_dynamic_columns_are_rejected(self):
        # Both coordinates must be in [1/4, 3/4] to pass. Their difference
        # is a multiple of 2**-54, too coarse to balance this spring pair.
        s = 700_000_000
        step = Fraction(2 * s + 1, 2**54)
        floor = float(abs(round(1 / step) * step - 1)) / np.sqrt(2)
        self.assertGreater(floor, 1e-8)
        k = np.array([[2, -1, 0], [-1, s + 1, -s], [0, -s, s + 1]])
        with self.assertRaisesRegex(ArithmeticError, "static_residual"):
            craig_bampton(FEMatrices(K=k, M=np.eye(3)), [0], 1)

        # Move the unit load to M_ib. Static columns vanish identically.
        k[0, 1] = k[1, 0] = 0
        m = [[2, 1, 0], [1, 1, 0], [0, 0, 1]]
        with self.assertRaisesRegex(ArithmeticError, "dynamic constraint"):
            craig_bampton(FEMatrices(K=k, M=m), [0], 1, enrich=True)

    def test_balanced_modal_pair_is_not_rejected_by_separate_matvecs(self):
        s = 2**39
        k = csr_matrix([[s + 1.0, -s], [-s, s + 1.0]])
        m = csr_matrix(np.eye(2))
        x = np.full((2, 1), 0.1)
        self.assertEqual(_balance(k, x, np.zeros_like(x), 1e-6, mass=(m, x, np.ones(1))), 0)

    def test_modal_residual_includes_low_bits_of_eigenvalue_times_mass(self):
        s = 2**39
        k = csr_matrix([[s + 10.0, -s], [-s, s + 10.0]])
        m = csr_matrix(0.1 * np.eye(2))
        x = np.ones((2, 1))
        exact = float(abs(10 - 100 * Fraction(0.1)) / (100 * Fraction(0.1)))
        actual = _balance(k, x, np.zeros_like(x), 1e-6, mass=(m, x, np.array([100.0])))
        self.assertAlmostEqual(actual / exact, 1.0, places=13)

    def test_repeated_modes_must_be_kept_together(self):
        # Matching frequencies alone cannot detect a rotated incomplete eigenspace.
        q = np.linalg.qr(np.random.default_rng(0).standard_normal((5, 5)))[0]
        k = np.diag([3.0, 1, 1, 2, 3, 5])
        k[1:, 1:] = q @ k[1:, 1:] @ q.T
        k[1:, 0] = k[0, 1:] = q[:, 0]
        fe = FEMatrices(M=np.eye(6), K=k)
        with self.assertRaisesRegex(ValueError, "clustered"):
            craig_bampton(fe, [0], 1)
        v, hz, _ = craig_bampton(fe, [0], 2)
        np.testing.assert_allclose(2 * np.pi * hz, [1, 1])
        z = k - 0.75 * np.eye(6)
        self.assertAlmostEqual(np.linalg.inv(v.T @ z @ v)[0, 0], np.linalg.inv(z)[0, 0])

    @unittest.skipUnless(CUDA, "optional CUDA solver")
    def test_cudss_and_lu_agree_on_physical_ports(self):
        import cupy as cp
        from nvmath.bindings import cudss

        if not cp.is_available():
            self.skipTest("a CUDA device is required")

        for boundary in ([6], [5, 1]):
            v, hz, _ = craig_bampton(self.fe, boundary, 2, enrich=True)
            with patch.object(cudss, "execute", wraps=cudss.execute) as execute:
                w, gpu_hz, _ = craig_bampton(self.fe, boundary, 2, enrich=True, cuda=True)
            phases = [call.args[1] for call in execute.call_args_list]
            self.assertEqual(phases.count(cudss.Phase.ANALYSIS), 1)
            self.assertEqual(phases.count(cudss.Phase.FACTORIZATION), 1)
            self.assertGreater(phases.count(cudss.Phase.SOLVE), 2)
            np.testing.assert_allclose(gpu_hz, hz, rtol=1e-10)

            def compliance(basis):
                z = self.fe.K - 0.05 * self.fe.M
                return np.linalg.inv(basis.T @ (z @ basis))[: len(boundary), : len(boundary)]

            np.testing.assert_allclose(compliance(w), compliance(v), atol=1e-11, rtol=1e-10)

        # Rank loss after the first correction: two independent columns must
        # still be submitted to cuDSS using the original three-column panel.
        from research.cuda_fem.correction_order import chain, dependent

        for fe, ports, modes in ((*chain(), 4), (dependent(), [0, 1, 2], 1)):
            for order in (2, 5):
                with self.subTest(ports=ports, order=order):
                    v, hz, _ = craig_bampton(fe, ports, modes, correction_order=order)
                    with patch.object(cudss, "execute", wraps=cudss.execute) as execute:
                        w, gpu_hz, report = craig_bampton(
                            fe, ports, modes, correction_order=order, cuda=True
                        )
                    phases = [call.args[1] for call in execute.call_args_list]
                    self.assertEqual(phases.count(cudss.Phase.FACTORIZATION), 1)
                    self.assertEqual(v.shape, w.shape)
                    self.assertEqual(report["correction_columns"], 2 * order)
                    np.testing.assert_allclose(gpu_hz, hz, rtol=1e-10)
                    for freq in (0.1, 0.3, 0.45, 0.65):
                        z = fe.K - freq**2 * fe.M

                        def transfer(q):
                            return q @ np.linalg.solve(q.T @ (z @ q), q[ports].T)

                        cpu = transfer(v)
                        relative = np.linalg.norm(transfer(w) - cpu) / np.linalg.norm(cpu)
                        self.assertLess(relative, 1e-9)

    @unittest.skipUnless(CUDA, "optional CUDA solver")
    def test_cudss_block_vector_block_and_lifetime(self):
        import cupy as cp

        from nhp.fem._cudss import factor

        if not cp.is_available():
            self.skipTest("a CUDA device is required")
        k = self.fe.K.copy()
        k.indptr = k.indptr.astype(np.int64)
        k.indices = k.indices.astype(np.int64)
        b = np.arange(21.0).reshape(7, 3)
        with cp.cuda.Stream(non_blocking=True), factor(k, 3) as solve:
            first = solve(b)
            for rhs in (b[:, 1], b[:, :1], 2 * b):
                x = solve(rhs)
                self.assertEqual(x.shape, rhs.shape)
                np.testing.assert_allclose(k @ x, rhs, atol=1e-13)
            np.testing.assert_allclose(k @ first, b, atol=1e-13)
            with self.assertRaises(ValueError):
                solve(b[:, :2])
        with self.assertRaisesRegex(RuntimeError, "released"):
            solve(b)

    @unittest.skipUnless(CUDA, "optional CUDA solver")
    def test_cudss_rejects_indefinite_interior(self):
        import cupy as cp

        if not cp.is_available():
            self.skipTest("a CUDA device is required")
        self.fe.K[2, 2] = -2
        with self.assertRaisesRegex(ArithmeticError, "factorization failed"):
            craig_bampton(self.fe, [0], 2, cuda=True)

    def test_check_last_gap_and_symmetry(self):
        for diag in ([3, 1, 1], [3, 1, 2, 2]):
            fe = FEMatrices(M=np.eye(len(diag)), K=np.diag(diag))
            with self.assertRaisesRegex(ValueError, "clustered"):
                craig_bampton(fe, [0], len(diag) - 2)
        fe = FEMatrices(M=np.eye(3), K=np.diag([3, 1, 2]))
        v, _, _ = craig_bampton(fe, [0], 1, enrich=True)
        self.assertEqual(v.shape, (3, 2))
        fe.K = fe.K + diags([1.0, 1.0], 1)
        with self.assertRaisesRegex(ValueError, "Symmetric"):
            craig_bampton(fe, [0], 1)
        for scale in (1e-200, 1e200):
            scaled = FEMatrices(M=fe.M, K=fe.K * scale)
            with patch("nhp.fem.reduction._factor") as factor:
                with self.assertRaisesRegex(ValueError, "Symmetric"):
                    craig_bampton(scaled, [0], 1)
                factor.assert_not_called()
