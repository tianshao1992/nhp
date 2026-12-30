"""Check cancellation and update rounding separately against rational arithmetic."""

import unittest
from fractions import Fraction
from importlib.util import find_spec

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from nhp.fem import accurate_residual, compensated_add


def examples():
    s, key = 2.0**-27, 2.0**-35
    yield (
        sparse.csr_matrix([[1 + s, -1.0], [-1.0, 1 - s + key]]),
        np.array([1 - s, 1.0]),
        np.zeros(2),
        np.array([-s * s, key]),
    )
    t, gap = 2.0**-56, 2.0**-37
    yield (
        sparse.csr_matrix([[1.0, -1.0], [-1.0, 1 + gap]]),
        np.ones(2),
        np.array([t, 0.0]),
        np.array([t, gap - t]),
    )


def rational_row(a, row, x, low):
    sl = slice(a.indptr[row], a.indptr[row + 1])
    return sum(
        Fraction(float(v)) * (Fraction(float(x[j])) + Fraction(float(low[j])))
        for j, v in zip(a.indices[sl], a.data[sl], strict=True)
    )


class StateTests(unittest.TestCase):
    def test_rational_equilibria_need_separate_products_and_updates(self):
        for i, (a, x, e, b) in enumerate(examples()):
            self.assertGreater(np.linalg.eigvalsh(a.toarray()).min(), 0)
            for row in range(2):
                self.assertEqual(rational_row(a, row, x, e), Fraction(float(b[row])))
            high, low = compensated_add(x, np.zeros_like(x), e)
            assert_array_equal(high, x)
            assert_array_equal(low, e)
            without = accurate_residual(a, high, b)
            self.assertEqual(bool(np.any(without)), bool(i))
            assert_array_equal(accurate_residual(a, high, b, low=low), np.zeros(2))

    def test_update_retains_imaginary_and_real_low_parts(self):
        one = np.ones((2, 3), complex) * (1 + 2j)
        saved = one.copy()
        tiny = one * 2.0**-56
        high, low = compensated_add(one, np.zeros_like(one), tiny, tiny / 2)
        assert_array_equal(high, one)
        assert_array_equal(low, tiny * 1.5)
        result, err = compensated_add(high, low, -one)
        assert_array_equal(result, low)
        assert_array_equal(err, 0.0)
        assert_array_equal(one, saved)

    def test_residual_uses_low_product_before_rounding(self):
        d = 2.0**-27
        a = sparse.csr_matrix([[1.0 + d, -1.0]])
        x = np.array([[1.0, -2.0], [1.0 + d, -2 * (1.0 + d)]])
        low = np.array([[1.0 - d, -2 * (1.0 - d)], [1.0, -2.0]]) * 2.0**-56
        b = np.zeros((1, 2))
        assert_array_equal(accurate_residual(a, x, b, low=low), np.array([[1.0, -2.0]]) * 2.0**-110)

    def test_reject_incompatible_and_nonfinite_states(self):
        a, x, e, b = next(examples())
        for bad in (e[:, None], e.astype("f"), e + 1j, np.full_like(e, np.inf)):
            with self.assertRaises(ValueError):
                compensated_add(x, e, b, bad)
            with self.assertRaises(ValueError):
                accurate_residual(a, x, b, low=bad)
        big = np.full(2, np.finfo(float).max)
        with self.assertRaises(ArithmeticError):
            compensated_add(big, e, big)


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class WarpProductTests(unittest.TestCase):
    def check_action(self, device):
        from nhp.fem.warp_compensated import CompensatedCSR

        for a, x, e, b in examples():
            op = CompensatedCSR(a, device=device)
            u, v = op.apply(x, e)
            assert_array_equal(u, b)
            assert_array_equal(v, np.zeros(2))
        rng = np.random.default_rng(3981)
        m, n = 12, 37
        a = sparse.csr_matrix(rng.standard_normal((m, n)))
        x = rng.standard_normal((n, 8)) + 1j * rng.standard_normal((n, 8))
        x = x[:, ::3]
        e = x * 2.0**-55
        u, v = CompensatedCSR(a, device=device).apply(x, e)
        self.assertTrue(np.any(v))
        for h, t, q, s in [(u.real, v.real, x.real, e.real), (u.imag, v.imag, x.imag, e.imag)]:
            for i in range(m):
                for j in range(q.shape[1]):
                    ref = rational_row(a, i, q[:, j], s[:, j])
                    diff = ref - Fraction(float(h[i, j])) - Fraction(float(t[i, j]))
                    self.assertLess(abs(float(diff)), 1.0e-28)

    def test_host_matches_exact_real_and_complex_rows(self):
        self.check_action("cpu")

    def test_cuda_matches_exact_real_and_complex_rows(self):
        import warp as wp

        if not wp.is_cuda_available():
            self.skipTest("No CUDA device")
        self.check_action("cuda:0")

    def test_csr_snapshot_repeated_indices_strided_column_and_empty_rows(self):
        from nhp.fem.warp_compensated import CompensatedCSR

        a = sparse.csr_matrix(([1.0, 2.0, -1.0, 0.25], [0, 0, 0, 1], [0, 3, 3, 4]), shape=(3, 2))
        a.indices = a.indices.astype(np.int64)
        a.indptr = a.indptr.astype(np.int64)
        x = np.arange(4).reshape(2, 2).astype(complex) * (1 + 1j)
        raw = a @ x
        op = CompensatedCSR(a)
        a.data[:] = np.nan
        for idx in (slice(None), 1):
            u, v = op.apply(x[:, idx])
            assert_array_equal(u, raw[:, idx])
            assert_array_equal(v, 0.0)
        zero = sparse.csr_matrix((3, 2))
        u, v = CompensatedCSR(zero).apply(x)
        assert_array_equal(u, np.zeros((3, 2)))
        assert_array_equal(v, u)

    def test_repeated_equilibrium_corrections_use_low_states(self):
        from nhp.fem.warp_compensated import CompensatedCSR

        _, (a, x, e, b) = examples()
        op = CompensatedCSR(a)
        r = b - op.apply(x)[0]
        dx = np.linalg.solve(a.toarray(), r)
        self.assertGreater(np.linalg.norm(r) / np.linalg.norm(b), 1.0e-6)
        assert_array_equal(x + dx, x)
        h, tail = compensated_add(x, np.zeros_like(e), dx)
        assert_allclose(tail, e, rtol=1.0e-14, atol=1.0e-30)
        assert_array_equal(op.apply(h, tail)[0], b)
        assert_array_equal(accurate_residual(a, h, b, low=tail), 0.0)

    def test_two_load_thermal_ring(self):
        from research.sparse_solvers.compensated import compare, ring

        a, x, step, b = ring(12)
        self.assertEqual(a.nnz, 36)
        for i in range(12):
            for j in range(2):
                self.assertEqual(rational_row(a, i, x[:, j], step[:, j]), Fraction(float(b[i, j])))
        results = compare(12)
        self.assertEqual(len(results), 4)
        for label, _, computed, host in results:
            self.assertEqual(computed, host)
            self.assertEqual(label == "retained", host == 0.0)
        with self.assertRaises(ValueError):
            ring(10)

    def test_invalid_inputs_and_overflow(self):
        from nhp.fem.warp_compensated import CompensatedCSR

        a, x, e, _ = next(examples())
        for bad in (a.tocsc(), a.astype("f"), a * 1j, a * np.inf, sparse.csr_matrix((0, 2))):
            with self.assertRaises(ValueError):
                CompensatedCSR(bad)
        op = CompensatedCSR(a)
        for bad in (x[:1], x[:, None, None], x * np.nan, x.astype("f"), np.empty((2, 0))):
            with self.assertRaises(ValueError):
                op.apply(bad)
            with self.assertRaises(ValueError):
                op.apply(x, bad)
        with self.assertRaises(ArithmeticError):
            CompensatedCSR(sparse.csr_matrix([[2.0]])).apply(np.array([np.finfo(float).max]))
