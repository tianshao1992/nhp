"""A device screen must preserve decisions on the unassembled pencil."""

import unittest
from fractions import Fraction as F
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.linalg import norm

from nhp.fem import ShiftedKrylov
from nhp.fem._cuda_replay import _CudaReplay
from nhp.fem.residual import _pencil_residual


class ReplayPolicyTests(unittest.TestCase):
    def test_real_matrices_only_and_lazy_setup(self):
        k = sparse.eye(1)
        for a, b, enable in [(k, k, 1), (k * 1j, k, True), (k, k * 1j, True)]:
            with self.assertRaises(ValueError):
                ShiftedKrylov(a, b, [1], 0, np.copy, cuda_replay=enable)
        with patch("nhp.fem._cuda_replay._CudaReplay", side_effect=AssertionError):
            solver = ShiftedKrylov(k, k, [1], 0, np.copy, cuda_replay=True)
            self.assertTrue(solver.solve(0).converged)
            # Strict defect correction always uses full host summation.
            solver = ShiftedKrylov(3 * k, k, [1], 0, lambda v: v / 3, cuda_replay=True)
            near = solver.solve(3 - 2.0**-40)
            self.assertTrue(near.converged)
            self.assertEqual(near.refinements, 2)
            self.assertEqual((solver.cuda_checks, solver.cuda_fallbacks), (0, 0))

    def test_invalid_storage_and_unsafe_ranges_do_not_launch(self):
        k = sparse.eye(2, format="csr")
        for bad in (-1, 2):
            m = k.copy()
            m.indices[0] = bad
            with self.assertRaisesRegex(ValueError, "CSR"):
                _CudaReplay(k, m, [1, 1])
        for scale in (2.0**-251, 2.0**251):
            probe = _CudaReplay(k * scale, k, [1, 1])
            self.assertIsNone(probe.screen(0j, [1, 1], 1e-8))
        n = 2**17
        m = sparse.csr_matrix((np.ones(n), np.zeros(n, dtype=int), [0, n, n]), shape=k.shape)
        self.assertIsNone(_CudaReplay(k, m, [1, 1]).screen(1, [1, 1], 1e-8))


@unittest.skipUnless(find_spec("cupy"), "Optional CuPy")
class CudaReplayTests(unittest.TestCase):
    def setUp(self):
        import cupy as cp

        if not cp.is_available():
            self.skipTest("No CUDA device")

    def test_lost_product_and_near_threshold_fallback(self):
        c = 2.0**40
        k = sparse.csr_matrix([[c + 1, -c], [-c, c + 1]])
        b = np.ones(2, complex)
        x = b + 2.0**-20
        assert_array_equal(b - k @ x, [0, 0])
        solver = ShiftedKrylov(k, k, b, 0, np.copy, cuda_replay=True)
        with patch("nhp.fem.shifted._pencil_residual", wraps=_pencil_residual) as host:
            assert_array_equal(solver._replay(0j, x, 1e-8), b - x)
            host.assert_not_called()
            for target in (norm(b - x), np.nextafter(norm(b - x), 0)):
                assert_array_equal(solver._replay(0j, x, target), b - x)
                self.assertIsNone(host.call_args.kwargs["target"])
            assert_array_equal(solver._replay(0j, b, 1e-8), [0, 0])
            self.assertEqual(host.call_count, 3)
        self.assertEqual((solver.cuda_checks, solver.cuda_fallbacks), (1, 3))

    def test_complex_triple_and_noncontiguous_field_against_fractions(self):
        rng = np.random.default_rng(192)
        n = 17
        k, m = (sparse.csr_matrix(rng.normal(size=(n, n))) for _ in range(2))
        x = (rng.normal(size=2 * n) + 1j * rng.normal(size=2 * n))[::2]
        s = 1.1 - 0.7j
        b = k @ x - s * (m @ x)
        # Keep cancellation but leave a defect large enough to screen.
        b += 2.0**-36 * (1 + 2j)
        ref = []
        for row, a, d in zip(b, k.toarray(), m.toarray(), strict=True):
            re, im = F(row.real), F(row.imag)
            for u, v, z in zip(a, d, x, strict=True):
                vr, vi = F(v) * F(s.real) - F(u), F(v) * F(s.imag)
                re += vr * F(z.real) - vi * F(z.imag)
                im += vr * F(z.imag) + vi * F(z.real)
            ref.append(complex(re, im))
        screen = _CudaReplay(k, m, b)
        result = screen.screen(s, x, 1e-8)
        self.assertIsNotNone(result)
        assert_allclose(result, ref, rtol=1e-14, atol=0)
        self.assertIsNone(screen.screen(s, x, norm(np.asarray(ref))))
        for scale in (2.0**-251, 2.0**251):
            self.assertIsNone(screen.screen(scale, x, 1e-8))
            self.assertIsNone(screen.screen(s, np.full(n, scale), 1e-8))

    def test_empty_rows_duplicate_entries_and_wide_row(self):
        n = 131
        width = 65537
        p = np.zeros(n + 1, dtype=np.int64)
        p[-1] = width
        values = np.ones(width)
        values[0], values[-1] = 2.0**54, -(2.0**54)
        k = sparse.csr_matrix((values, np.zeros(width, dtype=int), p), shape=(n, n))
        k.indptr = p
        k.indices = k.indices.astype(np.int64)
        b = np.ones(n, complex)
        ref = b.copy()
        ref[-1] -= width - 2
        result = _CudaReplay(k, sparse.csr_matrix(k.shape), b).screen(0j, b, 1e-8)
        assert_array_equal(result, ref)
        self.assertEqual(k.nnz, width)

    def test_scalar_and_block_decisions_match_host_at_resonance(self):
        k = sparse.eye(1) * 3
        s = 3.0 - (1 + 1j) * 2.0**-40

        def make(device):
            return ShiftedKrylov(
                k, sparse.eye(1), [1], 0, lambda r: r / 3, refine_steps=0, cuda_replay=device
            )

        host, gpu = make(False), make(True)
        for solver in (host, gpu):
            far, near, repeat = solver.solve_many([0, s, s], enrich=True)
            self.assertTrue(far.converged)
            self.assertFalse(near.converged)
            assert_array_equal(near.x, repeat.x)
            self.assertEqual(near.converged, solver.solve(s).converged)
        self.assertEqual((gpu.cuda_checks, gpu.cuda_fallbacks), (3, 0))
        self.assertEqual((host.cuda_checks, host.cuda_fallbacks), (0, 0))
        self.assertAlmostEqual(gpu.solve(s).residual, host.solve(s).residual, delta=1e-15)
