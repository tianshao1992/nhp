"""Check CSR preparation and factor updates without loading oneMKL."""

import unittest
from unittest.mock import Mock

import numpy as np
from scipy.sparse import csr_array, csr_matrix

from nhp.fem import _pardiso


class PardisoInputTests(unittest.TestCase):
    def test_invalid_column_rejected_before_symmetric_or_general_factorization(self):
        for dtype in (np.float64, np.complex128):
            for index in (-1, 2):
                a = csr_matrix(np.eye(2), dtype=dtype)
                a.indices[0] = index
                with self.assertRaises(ValueError):
                    _pardiso._matrix(a, dtype)
                self.assertEqual(a.indices[0], index)

    def test_symmetry_decision_is_scale_independent(self):
        for scale in (1.0, 1e-200, 1e200, 1e308):
            for difference in (0.0, 1e-13, 1e-10, 0.4):
                a = csr_matrix([[1.5, 0.25], [0.25 + difference, 1.3]]) * scale
                with self.subTest(scale=scale, difference=difference), np.errstate(all="raise"):
                    if difference < 1e-12:
                        upper = _pardiso._matrix(a, np.float64)
                        np.testing.assert_array_equal(upper.toarray(), np.triu(a.toarray()))
                    else:
                        with self.assertRaisesRegex(ValueError, "symmetric"):
                            _pardiso._matrix(a, np.float64)
        opposite = csr_matrix([[1e308, 1.2e308], [-1.2e308, 1e308]])
        with np.errstate(all="raise"), self.assertRaisesRegex(ValueError, "symmetric"):
            _pardiso._matrix(opposite, np.float64)

    def test_assembled_values_determine_symmetry_and_finiteness(self):
        # A cancelling diagonal pair must not inflate the denominator of the skew test.
        k = csr_matrix(([1e16, -1e16, 1.5, 0.25, 0.65, 1.3], [0, 0, 0, 1, 0, 1], [0, 4, 6]))
        before = k.data.copy()
        with self.assertRaisesRegex(ValueError, "symmetric"):
            _pardiso._matrix(k, np.float64)
        self.assertEqual(k.nnz, 6)
        np.testing.assert_array_equal(k.data, before)
        k.data[4] = 0.25
        before = k.data.copy()
        np.testing.assert_array_equal(_pardiso._matrix(k, np.float64).data, [1.5, 0.25, 1.3])
        np.testing.assert_array_equal(k.data, before)
        k.data[:2] = 1e308
        with self.assertRaisesRegex(ValueError, "finite"):
            _pardiso._matrix(k, np.float64)

    def test_caller_storage_and_returned_csr_are_independent(self):
        for kind in (csr_matrix, csr_array):
            for dtype in (np.float64, np.complex128):
                k = kind([[2.0, 0.3], [0.3, 2.0]], dtype=dtype)
                # Leave spare capacity and mixed-width indices for SciPy's format checks.
                k.data = np.append(k.data, 7.0)
                k.indices = np.append(k.indices, 1).astype(np.int64)
                k.indptr = k.indptr.astype(np.int32)
                buffers = {name: getattr(k, name) for name in ("data", "indptr", "indices")}
                before = {name: x.copy() for name, x in buffers.items()}
                prepared = _pardiso._matrix(k, dtype)
                for name, x in buffers.items():
                    self.assertIs(getattr(k, name), x)
                    self.assertFalse(np.shares_memory(getattr(prepared, name), x))
                prepared.data[:] = 0
                for name, x in buffers.items():
                    np.testing.assert_array_equal(x, before[name])

    def test_asymmetric_update_invalidates_handle_before_numerical_factorization(self):
        k = csr_matrix([[2.0, 0.2], [0.2, 2.0]])
        for scale in (1e200, 1e-200):
            stored = _pardiso._matrix(k, np.float64)
            old = stored.data.copy()
            native = Mock()
            solve = _pardiso._Solve(stored, native)
            wrong = csr_matrix([[2.0, 0.2], [0.7, 2.0]]) * scale
            with self.assertRaisesRegex(ValueError, "symmetric"):
                solve.refactor(wrong)
            np.testing.assert_array_equal(stored.data, old)
            with self.assertRaisesRegex(RuntimeError, "refactor failed"):
                solve(np.ones(2))
            with self.assertRaisesRegex(RuntimeError, "refactor failed"):
                solve.refactor(k)
            native.assert_not_called()

    def test_general_complex_update_preserves_structure_and_explicit_zeros(self):
        k = csr_matrix([[2.0, 1j], [3.0, 2.0]])
        stored = _pardiso._matrix(k, np.complex128)
        address = stored.data.ctypes.data
        native = Mock()
        solve = _pardiso._Solve(stored, native)
        k.data[1] = 0
        solve.refactor(k)
        native.assert_called_once_with(22)
        self.assertEqual(stored.data.ctypes.data, address)
        self.assertEqual(stored.nnz, 4)
        k.data[:] = 0
        np.testing.assert_array_equal(stored.toarray(), [[2, 0], [3, 2]])

    def test_rejected_rhs_can_retry_but_failed_factor_update_is_terminal(self):
        k = csr_matrix(np.eye(2) * 2.0)
        stored = _pardiso._matrix(k, np.float64)

        def phase(number, b=None, *, trans="N"):
            self.assertEqual(trans, "N")
            if number == 22:
                raise ArithmeticError("numerical update failed")
            self.assertEqual(number, 33)
            return b / 2

        native = Mock(side_effect=phase)
        solve = _pardiso._Solve(stored, native)
        for bad in ([1.0], [np.nan, 2.0], np.ones((2, 0)), [1j, 1j]):
            with self.assertRaises(ValueError):
                solve(bad)
        native.assert_not_called()
        rhs = np.asfortranarray([[1.0, 2.0], [3.0, 4.0]])
        x = solve(rhs)
        x[:] = 0
        np.testing.assert_array_equal(solve(rhs), [[0.5, 1.0], [1.5, 2.0]])
        with self.assertRaisesRegex(ArithmeticError, "update failed"):
            solve.refactor(k * 2)
        with self.assertRaisesRegex(RuntimeError, "refactor failed"):
            solve(rhs)
        self.assertEqual(native.call_count, 3)
