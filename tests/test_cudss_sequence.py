"""Symbolic reuse for SPD sequences. Host guards also run without CUDA."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from unittest.mock import Mock, patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_array, csr_matrix, diags

from nhp.fem import _cudss, cudss_sequence


def chain(n=11):
    return diags([-0.4, 2.0, -0.4], [-1, 0, 1], (n, n), format="csr")


class InputTests(unittest.TestCase):
    def test_invalid_before_loading_cuda(self):
        a = chain()
        for width in (0, 1.2, True):
            with self.assertRaises(ValueError), cudss_sequence(a, width):
                pass
        for bad in (a.tocsc(), a.astype(complex), a.astype(np.float32), a.toarray()):
            with self.assertRaises(TypeError), cudss_sequence(bad):
                pass
        broken = a.copy()
        broken.indices[-1] = 11
        nan = a.copy()
        nan.data[-2] = np.nan
        for bad in (broken, nan, -a, a[:, :-1], csr_matrix([[2.0, 0.5], [0.1, 1.0]])):
            with self.assertRaises(ValueError), cudss_sequence(bad):
                pass

    def test_assemble_private_pattern_without_eliminating_zeros(self):
        k = csr_array(([0.5, 2.0, -0.5, 0.0, 3.0], [1, 0, 1, 0, 1], [0, 3, 5]), (2, 2))
        a = _cudss._matrix(k)
        self.assertTrue(a.has_canonical_format)
        self.assertEqual(a.nnz, 4)
        self.assertEqual(k.nnz, 5)
        k.indices[:] = 0
        k.data[:] = -1
        assert_array_equal(a.toarray(), np.diag([2.0, 3.0]))

    def test_pattern_change_before_device_update_is_terminal(self):
        first = csr_matrix([[2.0, 1, 0, 0], [1, 2, 0, 0], [0, 0, 2, 1], [0, 0, 1, 2]])
        perm = [0, 2, 1, 3]
        other = first[perm][:, perm]
        assert_array_equal(first.indptr, other.indptr)
        for invalid in (other, chain(4), chain(5)):
            call, update = Mock(), Mock()
            solve = _cudss._Sequence(first, 1, call, update, lambda: 0)
            with self.assertRaisesRegex(ValueError, "pattern"):
                solve.refactor(invalid)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                solve(np.ones(4))
            with self.assertRaisesRegex(RuntimeError, "failed"):
                solve.refactor(first)
            call.assert_not_called()
            update.assert_not_called()

    def test_reject_wrong_owner_and_rhs_without_invalidating(self):
        device = Mock(return_value=0)
        call = Mock(side_effect=lambda b: b / 2)
        update = Mock(side_effect=ArithmeticError("numerical failure"))
        a = chain(3)
        solve = _cudss._Sequence(a, 3, call, update, device)
        with ThreadPoolExecutor(1) as pool:
            with self.assertRaisesRegex(RuntimeError, "thread"):
                pool.submit(solve.refactor, a).result()
        device.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "device"):
            solve(np.ones(3))
        device.return_value = 0
        for bad in ([1], [1, 2, np.inf], [1j, 1, 2], np.ones((3, 2)), np.empty((3, 0))):
            with self.assertRaises(ValueError):
                solve(bad)
        call.assert_not_called()
        update.assert_not_called()
        assert_array_equal(solve([2, 4, 8]), [1, 2, 4])
        with self.assertRaises(ArithmeticError):
            solve.refactor(a)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            solve(np.ones(3))
        call.assert_called_once()

    def test_nonfinite_solution_invalidates_sequence(self):
        call = Mock(return_value=np.full(3, np.nan))
        solve = _cudss._Sequence(chain(3), 1, call, Mock(), lambda: 0)
        with self.assertRaisesRegex(ArithmeticError, "Non-finite"):
            solve(np.ones(3))
        with self.assertRaisesRegex(RuntimeError, "failed"):
            solve(np.ones(3))
        call.assert_called_once()


@unittest.skipUnless(find_spec("cupy") and find_spec("nvmath"), "optional CUDA solver")
class DeviceTests(unittest.TestCase):
    def setUp(self):
        import cupy as cp

        if not cp.is_available():
            self.skipTest("a CUDA device is required")

    def test_one_analysis_three_numeric_factors_and_caller_ownership(self):
        import cupy as cp
        from nvmath.bindings import cudss as lib

        a = chain(71)
        a.indices = a.indices.astype(np.int64)
        a.indptr = a.indptr.astype(np.int64)
        initial, other = a.copy(), a.copy()
        other.data[other.data < 0] = 0  # retain the coordinates of vanished couplings
        other.setdiag(np.linspace(1.5, 5.5, 71))
        b = np.random.default_rng(60).normal(size=(71, 3))
        original_rhs = b.copy()
        with (
            cp.cuda.Stream(non_blocking=True),
            patch.object(lib, "execute", wraps=lib.execute) as execute,
            patch.object(lib, "matrix_create_csr", wraps=lib.matrix_create_csr) as descriptor,
            cudss_sequence(a, 3) as solve,
        ):
            a.data[:] = -1
            x = solve(b)
            saved = x.copy()
            solve.refactor(other)
            y = solve(b[:, 0])
            z = solve(b[:, 1:2])
            solve.refactor(initial)
            again = solve(b)
        phases = [call.args[1] for call in execute.call_args_list]
        descriptor.assert_called_once()
        self.assertEqual(phases.count(lib.Phase.ANALYSIS), 1)
        self.assertEqual(phases.count(lib.Phase.FACTORIZATION), 3)
        self.assertEqual(phases.count(lib.Phase.SOLVE), 4)
        assert_array_equal(b, original_rhs)
        assert_array_equal(saved, x)
        assert_allclose(x, np.linalg.solve(initial.toarray(), b), atol=1e-13)
        assert_allclose(initial @ again, b, atol=1e-13)
        assert_allclose(other @ y, b[:, 0], atol=1e-13)
        assert_allclose(other @ z, b[:, 1:2], atol=1e-13)
        with self.assertRaisesRegex(RuntimeError, "released"):
            solve(b)
        with self.assertRaisesRegex(RuntimeError, "released"):
            solve.refactor(initial)

    def test_indefinite_update_cannot_reuse_old_factor(self):
        a = chain(2)
        bad = csr_matrix([[1.0, 2.0], [2.0, 1.0]])
        with cudss_sequence(a) as solve:
            assert_allclose(a @ solve([1, 2]), [1, 2], atol=1e-13)
            with self.assertRaisesRegex(ArithmeticError, "factorization failed"):
                solve.refactor(bad)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                solve([1, 2])
        with cudss_sequence(a) as fresh:
            assert_allclose(a @ fresh([1, 2]), [1, 2], atol=1e-13)
