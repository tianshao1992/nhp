"""Right-preconditioned Arnoldi on a fixed shifted pencil."""

import unittest
from unittest.mock import Mock

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.fem import ShiftedKrylov


class ShiftedTests(unittest.TestCase):
    def test_one_anchor_for_complex_shifts_noncommuting_and_singular_mass(self):
        k = sparse.diags([0.3, 4.0, -1.0], [-1, 0, 1], shape=(12, 12), format="csr")
        m = sparse.diags(np.arange(12.0), format="csr")
        b = np.arange(12.0) + 1j
        anchor = 0.17 - 0.04j
        inverse = Mock(wraps=splu((k - anchor * m).tocsc()).solve)
        basis = ShiftedKrylov(k, m, b, anchor, inverse)
        for shift in (anchor, anchor + 0.001j, 0.8 - 0.03j, 0.1, anchor):
            result = basis.solve(shift, rtol=1e-11)
            self.assertTrue(result.converged)
            self.assertEqual(inverse.call_count, result.dimension)
            ref = np.linalg.solve((k - shift * m).toarray(), b)
            assert_allclose(result.x, ref, rtol=1e-9, atol=1e-10)
        count = inverse.call_count
        basis.solve(anchor)
        self.assertEqual(inverse.call_count, count)

    def test_invariant_subspace_and_zero_mass(self):
        for m in (sparse.eye(5), sparse.csr_matrix((5, 5))):
            basis = ShiftedKrylov(sparse.eye(5), m, np.ones(5), 0, np.copy)
            result = basis.solve(1j)
            self.assertEqual(result.dimension, 1)
            self.assertTrue(result.converged)
            assert_allclose(result.x, 1 / (1 - 1j * m.diagonal()))

    def test_limit_and_wrong_anchor_never_claim_success(self):
        k = sparse.eye(4)
        m = sparse.diags(np.arange(4.0))
        b = np.ones(4)
        basis = ShiftedKrylov(k, m, b, 0, np.copy, max_basis=1)
        self.assertFalse(basis.solve(0.2).converged)
        self.assertTrue(basis.solve(0).converged)
        wrong = ShiftedKrylov(k, m, b, 0, lambda r: r * 0.5)
        result = wrong.solve(0)
        self.assertFalse(result.converged)
        self.assertAlmostEqual(result.residual, 0.5)

    def test_bad_inputs(self):
        a = sparse.eye(2)
        for b in ([0, 0], [0], [np.nan, 0], [[1], [1]]):
            with self.assertRaises(ValueError):
                ShiftedKrylov(a, a, b, 0, np.copy)
        for width in (0, True, 1.5):
            with self.assertRaises(ValueError):
                ShiftedKrylov(a, a, [1, 1], 0, np.copy, max_basis=width)
        basis = ShiftedKrylov(a, a, [1, 1], 0, lambda r: np.nan * r)
        with self.assertRaises(ValueError):
            basis.solve(np.inf)
        with self.assertRaisesRegex(ArithmeticError, "anchor"):
            basis.solve(0.2)
