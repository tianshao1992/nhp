"""Schur action, local factor reuse and independent full equation checks."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.fem import SchurPCG, layer_partition
from research.sparse_solvers.reservoir import node_graph
from research.sparse_solvers.reservoir_schur import study
from research.sparse_solvers.schur import METHODS, beam, measure, partition


def chain(n=8):
    return sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")


class SchurTests(unittest.TestCase):
    def test_layer_cuts_preserve_xyz_and_match_explicit_interface(self):
        # One long y-to-z edge only. Permute whole nodes, not the xyz components.
        k = sparse.kron(chain(17), np.eye(3), format="lil")
        k[1, 20] = k[20, 1] = -0.05
        order = np.random.default_rng(5).permutation(17)
        dofs = (3 * order[:, None] + np.arange(3)).ravel()
        a = k.tocsr()[dofs][:, dofs]
        graph = node_graph(a, chunk=3)
        before = graph.copy()
        tags = layer_partition(graph, 3, seed=int(np.argmin(order)))
        assert_array_equal(np.unique(tags), [-1, 0, 1, 2])
        self.assertEqual((graph != before).nnz, 0)
        labels = np.repeat(tags, 3)
        g, i = np.flatnonzero(labels < 0), np.flatnonzero(labels >= 0)
        rows, cols = a.nonzero()
        coupled = (labels[rows] >= 0) & (labels[cols] >= 0)
        assert_array_equal(labels[rows[coupled]], labels[cols[coupled]])
        dense = a.toarray()
        c = dense[np.ix_(g, g)]
        b = dense[np.ix_(i, g)]
        schur = c - b.T @ np.linalg.solve(dense[np.ix_(i, i)], b)
        rhs = np.column_stack([labels >= 0, labels < 0]).astype(float)
        reference = splu(a.tocsc()).solve(rhs)
        for method in ("jacobi", "principal"):
            solver = SchurPCG(a, labels, preconditioner=method)
            eye = np.eye(len(g))
            assert_allclose(solver.operator @ eye, schur, atol=1e-13)
            v = np.arange(len(g), dtype=float)
            expected = np.linalg.solve(c, v) if method == "principal" else v / np.diag(c)
            assert_allclose(solver._precondition(v), expected)
            out = solver.solve(rhs, rtol=1e-11)
            self.assertTrue(out.converged)
            assert_allclose(out.x, reference, atol=1e-9, rtol=1e-10)

    def test_undirected_layers_and_impossible_cuts(self):
        upper = sparse.triu(chain(9), k=1)
        labels = layer_partition(upper, 5, seed=4)
        assert_array_equal(labels[1::2], -np.ones(4))
        assert_array_equal(np.sort(labels[::2]), np.arange(5))
        with self.assertRaisesRegex(ValueError, "layers"):
            layer_partition(upper, 5, seed=4, peripheral=False)
        with self.assertRaisesRegex(ValueError, "connected"):
            layer_partition(sparse.eye(6), 2)
        with self.assertRaisesRegex(ValueError, "layers"):
            layer_partition(sparse.csr_matrix(np.ones((6, 6))), 2)
        for parts, seed in ((2, 9), (2, -1), (1, 0), (3.2, 1), (True, 0), (6, 0)):
            with self.assertRaises(ValueError):
                layer_partition(upper, parts, seed=seed)

    def test_graph_study_has_common_loads_and_unrepeated_controls(self):
        a = sparse.kron(chain(31), np.eye(3), format="csr")
        options = dict(
            parts=[2, 3],
            methods=["Nodal", "SuperLU", "SuperLU-Symmetric", "Schur", "Schur-Principal"],
            max_nodes=20,
            loads=2,
            repeat=1,
            rtol=1e-10,
            maxiter=100,
        )
        rows = list(study(a, 15, 6, **options))
        self.assertEqual(len(rows), 22)
        for r in rows:
            self.assertEqual((r["n"], r["columns"]), (39, 2))
            self.assertTrue(r["passed"])
            self.assertLess(r["forward"], 1e-8)
            self.assertAlmostEqual(r["cold_ms"], r["partition_ms"] + r["total_ms"])
            if r["parts"]:
                self.assertGreaterEqual(r["imbalance"], 1)
                self.assertGreater(r["largest_nnz"], 0)
                self.assertGreaterEqual(r["interior_nnz"], r["largest_nnz"])
                self.assertEqual(
                    r["factor_nnz"] > r["interior_nnz"], r["method"] == "Schur-Principal"
                )
            else:
                self.assertEqual((r["partition_ms"], r["interface"]), (0, 0))

    def test_overlapping_sparse_traces_match_explicit_schur_and_dense_projection(self):
        # Six interface nodes, permuted numbering and overlapping coarse supports.
        order = np.random.default_rng(41).permutation(13)
        a = chain(13)[order][:, order]
        labels = np.array([0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6])[order]
        z = np.array([[1.0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 1, 2], [0, 0, 1], [1, 0, 1]])
        ref = SchurPCG(a, labels, coarse=z)
        scaled = sparse.csr_matrix(z * [1e-6, 1.0, 1e6])
        before = scaled.copy()
        solver = SchurPCG(a, labels, coarse=scaled)
        assert_array_equal(scaled.toarray(), before.toarray())
        g, i = solver.interface, np.flatnonzero(labels >= 0)
        d, b = a[g][:, g].toarray(), a[i][:, g].toarray()
        s = d - b.T @ np.linalg.solve(a[i][:, i].toarray(), b)
        assert_allclose(solver._st.toarray(), s @ solver._t.toarray(), atol=1e-13)
        eye = np.eye(len(g))
        m = solver._precondition(eye)
        assert_allclose(m, ref._precondition(eye), atol=1e-12)
        assert_allclose(m, m.T, atol=1e-13)
        self.assertGreater(np.linalg.eigvalsh(m)[0], 0)
        self.assertGreater(solver.coarse_factor_nnz, 0)
        u = np.arange(13.0)
        u[g] = z @ np.array([2.0, -1.0, 3.0])
        out = solver.solve(a @ u)
        self.assertEqual(out.steps[0], 0)
        assert_allclose(out.x, u, atol=1e-12)

    def test_sparse_trace_rank_checks_and_no_global_dense_basis(self):
        a = chain(62)
        labels = np.full(62, -1)
        labels[0] = labels[-1] = 0
        # All 30 columns are active at the same subdomain. Exercise chunking.
        z = np.vstack([np.eye(30), np.eye(30)])
        z[0] = 1
        rng = np.random.default_rng(3)
        b = rng.normal(size=(62, 2))
        with patch("nhp.fem.schur._coarse", side_effect=AssertionError("dense basis")):
            solver = SchurPCG(a, labels, coarse=sparse.csc_matrix(z), preconditioner="principal")
        self.assertLess(solver.trace_bytes, 2 * z.nbytes)
        assert_allclose(solver.solve(b, rtol=1e-11).x, np.linalg.solve(a.toarray(), b), atol=1e-8)
        for delta in (0.0, 1e-9):
            modes = np.column_stack([z[:, 0], z[:, 0] + delta * z[:, 1]])
            with self.assertRaises(ArithmeticError):
                SchurPCG(a, labels, coarse=sparse.csr_matrix(modes))
        for bad in (z[:-1], z * 0, z * 1j, z * np.nan):
            with self.assertRaises(ValueError):
                SchurPCG(a, labels, coarse=sparse.csr_matrix(bad))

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
                row = measure(model, labels, modes, 2, method, 1, 1e-10, 400, probe=True)
                self.assertTrue(row["passed"])
                self.assertLess(row["forward"], 1e-6)
                self.assertLess(row["output"], 1e-6)
                if method.startswith("Schur"):
                    self.assertGreater(row["action_us"], 0)
                    self.assertGreater(row["precondition_us"], 0)
