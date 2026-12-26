"""测点修正不改变位移场 / Test identities independently of convergence."""

import unittest
from importlib.util import find_spec

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from nhp.fem import PCG
from research.sparse_solvers.adjoint import collocated, corrected, measure, solve_columns
from research.sparse_solvers.schur import beam


class AdjointTests(unittest.TestCase):
    def test_refine_only_columns_with_visible_cross_responses(self):
        a = sparse.csr_matrix([[1, 1e-7, 0], [1e-7, 1, 0], [0, 0, 1]])
        solver, f = PCG(a), np.eye(3)
        opts = dict(rtol=1e-6, goal=1e-9)
        first, last = collocated(solver, f, **opts)
        assert_array_equal(first[1]["steps"], [1, 1, 1])
        assert_array_equal(last[1]["steps"], [2, 2, 1])
        self.assertTrue(first[1]["balanced"] and last[1]["balanced"])
        self.assertGreater(first[1]["estimate"][0], 1e-8)
        self.assertLess(last[1]["estimate"].max(), 1e-9)
        assert_allclose(first[0], f)
        assert_allclose(last[0], np.linalg.inv(a.toarray()), atol=1e-13)
        self.assertEqual(len(list(collocated(solver, f, maxiter=1, **opts))), 1)
        (failed,) = collocated(solver, f, maxiter=1)
        self.assertFalse(failed[1]["balanced"])
        with self.assertRaises(ValueError):
            list(collocated(solver, np.zeros_like(f)))

    def test_small_estimate_cannot_exclude_an_unresolved_soft_mode(self):
        a = sparse.csr_matrix([[1, 1 - 1e-12], [1 - 1e-12, 1]])
        f = np.array([[1 + 1e-7], [1 - 1e-7]])
        ((x, info),) = collocated(PCG(a), f, rtol=1e-6)
        self.assertTrue(info["balanced"])
        self.assertLess(info["estimate"][0], 1e-10)
        truth = f.T @ np.linalg.solve(a.toarray(), f)
        self.assertGreater(abs((f.T @ x / truth - 1).item()), 0.01)

    def test_both_residual_identities_with_inexact_columns(self):
        # Deliberately nonsymmetric solely to catch a missing transpose in the identity.
        a = sparse.csr_matrix([[3.0, -1, 0], [0, 1, 1], [1, 0, 4]])
        c = sparse.csr_matrix([[1.0, 0, -1], [0, 1, 0]])
        rng = np.random.default_rng(834)
        exact, x, z = [rng.normal(size=(3, n)) for n in (4, 4, 2)]
        b, original = a @ exact, x.copy()
        y = corrected(a, b, c, x, z)
        defect = c.T.toarray() - a.T @ z
        assert_allclose(y - z.T @ b, defect.T @ x, atol=1e-13)
        assert_allclose(c @ exact - y, defect.T @ (exact - x), atol=1e-13)
        assert_array_equal(x, original)
        dual = np.linalg.solve(a.toarray().T, c.T.toarray())
        assert_allclose(corrected(a, b, c, x, dual), c @ exact, atol=1e-13)

    def test_recheck_original_transpose_even_when_primal_passes(self):
        a = sparse.csr_matrix([[1.0, 2e-13], [0, 2]])
        b = np.array([[1.0], [0.0]])
        solver = PCG(a)
        x, info = solve_columns(solver, sparse.csr_matrix(b), 1e-8, 10, dual=True)
        assert_allclose(info["residual"], np.linalg.norm(b - a.T @ x), rtol=1e-13)
        self.assertGreater(info["residual"], 0)
        with self.assertRaises(ValueError):
            solve_columns(solver, np.zeros_like(b), 1e-8, 10)

    @unittest.skipUnless(find_spec("pyamg") and find_spec("skfem"), "Optional AMG and H8")
    def test_reuse_many_loads_and_independent_failure_status(self):
        system, modes = beam(8, 2, 5, manufactured=True)
        for k in (1, 400):
            rows = {r["route"]: r for r in measure(system, modes, "Elastic6", 1, maxiter=k)}
            self.assertEqual(set(rows), {"loose", "strict", "dual", "corrected"})
            self.assertEqual(rows["dual"]["primal_ms"], 0)
            self.assertEqual(rows["corrected"]["dual_ms"], rows["dual"]["dual_ms"])
            self.assertEqual(rows["corrected"]["primal_ms"], rows["loose"]["primal_ms"])
            self.assertEqual(rows["corrected"]["loads"], 5)
            if k == 1:
                self.assertTrue(all(not r["passed"] for r in rows.values()))
            else:
                self.assertTrue(rows["corrected"]["passed"])
                self.assertLess(rows["corrected"]["output"], 1e-10)
