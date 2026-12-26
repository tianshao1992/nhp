"""Schur action, local factor reuse and independent full equation checks."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.fem.schur import SchurPCG
from research.sparse_solvers.schur import METHODS, beam, measure, partition


def chain(n=8):
    return sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")


class SchurTests(unittest.TestCase):
    def test_matrix_free_action_permuted_and_nonconsecutive_labels(self):
        order = [4, 5, 1, 7, 3, 2, 0, 6]
        labels = np.array([20, 20, -1, 30, 30, -1, 10, 10])[order]
        a = chain()[order][:, order]
        solver = SchurPCG(a, labels)
        interior = np.flatnonzero(labels >= 0)
        g = np.flatnonzero(labels == -1)
        assert_array_equal(solver.interface, g)
        dense = a.toarray()
        block = dense[np.ix_(interior, interior)]
        edge = dense[np.ix_(interior, g)]
        schur = dense[np.ix_(g, g)] - edge.T @ np.linalg.solve(block, edge)
        assert_allclose(solver.operator @ np.eye(len(g)), schur, atol=1e-13)
        u = np.arange(1.0, 9.0)
        assert_allclose(solver.solve(a @ u).x, u, atol=1e-12)

    def test_shared_factors_mixed_rhs_and_zero_load(self):
        a = chain()
        b = np.arange(8.0)
        loads = np.column_stack([b, b * 0, b[::-1] * 1e-16])
        original = loads.copy()
        with patch("nhp.fem.schur.splu", wraps=splu) as factor:
            solver = SchurPCG(a, [0, 0, -1, 1, 1, -1, 2, 2], preconditioner="principal")
            self.assertEqual(factor.call_count, 4)
            out = solver.solve(loads)
            self.assertTrue(out.converged)
            self.assertEqual(out.steps[1], 0)
            assert_array_equal(loads, original)
            assert_array_equal(out.x[:, 1], 0)
            ref = np.linalg.solve(a.toarray(), loads)
            assert_allclose(out.x, ref, rtol=1e-12, atol=0)
            assert_allclose(solver.solve(b).x, ref[:, 0])
            self.assertEqual(factor.call_count, 4)

    def test_coarse_trace_recovers_the_exact_direction(self):
        a = chain()
        labels = [0, 0, -1, 1, 1, -1, 2, 2]
        x = np.arange(1.0, 9.0)
        trace = x[[2, 5]]
        out = SchurPCG(a, labels, coarse=trace).solve(a @ x)
        self.assertTrue(out.converged)
        self.assertEqual(out.steps[0], 0)
        assert_allclose(out.x, x, atol=1e-13)
        with self.assertRaises(ValueError):
            SchurPCG(a, labels, coarse=np.column_stack([trace, trace]))

    def test_true_residual_after_roundoff_and_isolated_subdomain(self):
        a = sparse.csr_matrix([[1.0, 1e-13, 0], [0, 1, 0], [0, 0, 2]])
        out = SchurPCG(a, [0, -1, 1]).solve(np.ones(3), rtol=1e-14)
        self.assertTrue(out.converged)
        self.assertGreater(out.restarts[0], 0)
        assert_allclose(a @ out.x, 1, atol=1e-14, rtol=0)

    def test_budget_returns_full_solution_and_checks_both_residuals(self):
        a = sparse.block_diag([[[1e12, 1e3], [1e3, 1.0]], [[2.0]]], format="csr")
        b = np.array([1e12, 0.0, 0.0])
        solver = SchurPCG(a, [-1, -1, 0])
        out = solver.solve(b, maxiter=1)
        self.assertFalse(out.converged)
        self.assertLess(out.residual[0], 1e-8)
        self.assertGreater(out.scaled_residual[0], 1e-5)
        self.assertTrue(solver.solve(b).converged)

    def test_partition_and_input_checks(self):
        a = chain(3)
        for labels in ([0, 1, -1], [-1, -1, -1], [0, 0, 0], [1, -2, -1], [0, -1], [0.1, -1, 1]):
            with self.assertRaises(ValueError):
                SchurPCG(a, labels)
        labels = [0, -1, 1]
        for matrix in (-a, a.toarray(), sparse.triu(a), a * 1j, a * np.nan):
            with self.assertRaises(ValueError):
                SchurPCG(matrix, labels)
        with self.assertRaises(ValueError):
            SchurPCG(a, labels, preconditioner="invalid")
        solver = SchurPCG(a, labels)
        for b in ([1], np.ones((3, 0)), [1, 2, 1j], [1, np.inf, 2]):
            with self.assertRaises(ValueError):
                solver.solve(b)
        for options in (dict(rtol=0), dict(maxiter=-1), dict(maxiter=True)):
            with self.assertRaises(ValueError):
                solver.solve(np.ones(3), **options)
        with self.assertRaises(ValueError):
            partition(4, 2, 3)

    def test_indefinite_interior_and_interface_are_rejected(self):
        a = sparse.csr_matrix([[1.0, 2, 0], [2, 1, 0], [0, 0, 2]])
        with self.assertRaisesRegex(ArithmeticError, "positive definite"):
            SchurPCG(a, [0, 0, -1])
        with self.assertRaisesRegex(ArithmeticError, "curvature"):
            SchurPCG(a, [0, -1, 1]).solve([0, 1, 0])

    @unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem")
    def test_h8_section_and_independent_reference(self):
        labels = partition(8, 2, 2)
        self.assertEqual(sum(labels == -1), 27)
        for manufactured in (False, True):
            model, modes = beam(8, 2, 3, manufactured)
            for method in METHODS:
                row = measure(model, labels, modes, 2, method, 1, 1e-10, 400)
                self.assertTrue(row["passed"])
                self.assertLess(row["forward"], 1e-6)
                self.assertLess(row["output"], 1e-6)
