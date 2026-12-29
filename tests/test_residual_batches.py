"""CSR row limits must preserve the exact residual and avoid widening row pointers."""

import unittest
from bisect import bisect_right
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_array_equal
from scipy import sparse

from nhp.fem import residual


def _oracle(ptr, start, limit=65536):
    """Use Python integers even at the signed pointer limit."""
    values = ptr.tolist()
    return max(start + 1, bisect_right(values, values[start] + limit) - 1)


def _typed(a, dtype):
    # Small SciPy matrices often default to int32 even for int64 input.
    a.indices = a.indices.astype(dtype)
    a.indptr = a.indptr.astype(dtype)
    return a


class ResidualBatchTests(unittest.TestCase):
    def test_boundaries_and_progress(self):
        for dtype in (np.int32, np.int64):
            top = int(np.iinfo(dtype).max)
            for values in (
                [0, 0, 0, 1, 8, 8, 8, 9, 9],
                [0, 65537, 65537, 65539, 131075, 131075],
                [0, 4096, 8192, 8192, 65536, 65537, 131072],
                [0, top - 65537, top - 65536, top - 99, top - 1, top, top],
            ):
                ptr = np.array(values, dtype=dtype)
                for start in range(len(values) - 1):
                    for limit in (1, 8, 8192, 65536):
                        with self.subTest(dtype=dtype, ptr=values, start=start, limit=limit):
                            self.assertEqual(
                                residual._batch_stop(ptr, start, limit),
                                _oracle(ptr, start, limit),
                            )

    def test_search_uses_pointer_dtype(self):
        class Observed(np.ndarray):
            def searchsorted(self, key, **kwargs):
                keys.append(key)
                return super().searchsorted(key, **kwargs)

        for dtype in (np.int32, np.int64):
            keys = []
            ptr = np.array([0, 1, 8193, 8193, 8194], dtype=dtype).view(Observed)
            self.assertEqual(residual._batch_stop(ptr, 1, 8192), 3)
            self.assertEqual(keys, [8193])
            self.assertIsInstance(keys[0], dtype)

    def test_real_and_complex_actions_with_different_sparsity(self):
        rng = np.random.default_rng(198)
        n = 65537

        def matrix(widths, dtype):
            cols = np.concatenate([np.arange(w) for w in widths])
            ptr = np.cumsum([0, *widths])
            values = rng.normal(size=len(cols))
            return _typed(sparse.csr_matrix((values, cols, ptr), shape=(len(widths), n)), dtype)

        k = matrix([1, 65535, 0, 0, 3, n, 0], np.int32)
        m = matrix([0, 1, 8192, 0, 2, 0, 0], np.int64)
        b, x = rng.normal(size=7), rng.normal(size=n)
        z = x + 1j * rng.normal(size=n)

        def results():
            yield residual.accurate_residual(k, x, b)
            yield residual._sum_actions(b, (-1, k, x), (0.25, m, x))
            for fast in (False, True):
                yield from residual._pencil_batches(k, m, 0.25j, z, b, segmented=fast)

        with patch.object(residual, "_batch_stop", side_effect=_oracle):
            expected = list(results())
        for actual, correct in zip(results(), expected, strict=True):
            assert_array_equal(actual, correct)
        self.assertEqual(expected[0][-1], b[-1])
        self.assertEqual(expected[1][-1], b[-1])

    def test_roundoff_bounds_match_integer_partition(self):
        # No empty rows are allowed for the SPD roundoff screen.
        n = 32769
        a = sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
        scale = np.linspace(0.75, 1.25, n)
        for dtype in (np.int32, np.int64):
            _typed(a, dtype)
            with patch.object(residual, "_batch_stop", side_effect=_oracle):
                expected = residual._roundoff_limits(a, scale)
            self.assertEqual(residual._roundoff_limits(a, scale), expected)
