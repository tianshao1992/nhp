"""Independent SPD checks. Small tests require no external meshes."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from scipy.sparse.linalg import spsolve

from research.sparse_solvers.penalty import sweep
from research.sparse_solvers.run import bench
from research.sparse_solvers.solvers import errors, measure
from research.sparse_solvers.systems import clustered, grid, weak_mode


class SparseSolverTests(unittest.TestCase):
    def test_collocated_compliance_error_is_quadratic(self):
        from scipy.sparse import csr_matrix

        case = grid(8, columns=3)
        case.observer = csr_matrix(case.b.T)
        e = np.random.default_rng(0).normal(size=case.b.shape) * 1e-4
        row = errors(case, case.reference + e)

        def norm(u):
            return np.linalg.norm(u, axis=0)

        expected = norm(e.T @ (case.a @ e)) / norm(case.observer @ case.reference)
        self.assertAlmostEqual(row["corrected_output"], max(expected), places=13)
        self.assertGreater(row["output"], row["corrected_output"])
        case.observer = case.observer[[1, 0, 2]]
        self.assertIsNone(errors(case, case.reference + e)["corrected_output"])

    def test_checked_column_failure_survives_plain_csr_recheck(self):
        from nhp.fem import PCG, PCGResult

        case = grid(8, columns=2)
        # Simulate cancellation in the ordinary CSR check on the first column.
        rows = [
            PCGResult(case.reference[:, 0], 7, 1e-5, 2e-5, 1, False),
            PCGResult(case.reference[:, 1], 4, 1e-12, 1e-12, 0, True),
        ]
        with patch.object(PCG, "solve", side_effect=rows):
            row = measure(case, "CPU-Checked", 1)
        self.assertFalse(row["passed"])
        self.assertEqual(row["residual"], 1e-5)
        self.assertEqual(row["scaled_residual"], 2e-5)

    def test_legacy_cg_tolerance_keyword(self):
        from scipy.sparse.linalg import cg

        def legacy(a, b, *, tol, **kwargs):
            self.assertEqual(tol, 1e-9)
            return cg(a, b, rtol=tol, **kwargs)

        with patch("scipy.sparse.linalg.cg", legacy):
            self.assertTrue(measure(grid(8), "CPU-J", 1, rtol=1e-9)["passed"])

    def test_manufactured_box_and_matrix_restriction(self):
        for kind in ("shift", "poisson"):
            case = grid(13, 3, kind=kind, manufactured=True)
            row = measure(case, "CPU-DST", 0)
            self.assertTrue(row["passed"])
            self.assertLess(row["forward"], 1e-12)
        with self.assertRaises(ValueError):
            measure(grid(8, 3, kind="penalty"), "CPU-DST", 0)

    @unittest.skipUnless(find_spec("pyamg"), "Optional PyAMG")
    def test_block_iteration_budget_and_worst_rhs(self):
        case = grid(30, kind="poisson", columns=4)
        self.assertFalse(measure(case, "CPU-Block", 1, maxiter=1)["passed"])
        block = measure(case, "CPU-Block", 1)
        self.assertTrue(block["passed"])
        self.assertLess(block["forward"], 1e-7)

    def test_force_recovery_for_a_closed_penalty(self):
        rows = list(sweep(["SuperLU"], side=10))
        self.assertEqual(len(rows), 8)
        self.assertLess(rows[0]["force_error"], 1e-12)
        self.assertLess(rows[0]["balance_error"], 1e-12)
        self.assertAlmostEqual(rows[-1]["reference"], 1.0, places=10)

    @unittest.skipUnless(find_spec("skfem") and find_spec("pyamg"), "Optional H8 + AMG")
    def test_constrained_beam_and_spring_reactions(self):
        from research.sparse_solvers.verification import cantilever, iterative, springs

        k, modes = cantilever(nx=8, width=2)
        self.assertEqual(modes.shape, (8 * 3 * 3 * 3, 6))
        weak, corrected, *solid = iterative(k, modes, side=20)
        self.assertGreater(weak["forward"], 0.95)
        self.assertLess(corrected["forward"], 1e-6)
        for row in solid:
            self.assertTrue(row["converged"])
            self.assertLess(row["forward"], 1e-6)
        for row in springs(k):
            self.assertLess(row["displacement"], 1e-9)
            self.assertLess(row["force_abs"], 1e-9)
            self.assertLess(row["equilibrium"], 1e-9)

    def test_dirichlet_spectrum_and_rank_one_contact(self):
        for dim in (2, 3):
            for kind in ("shift", "poisson", "penalty", "near", "units"):
                with self.subTest(dim=dim, kind=kind):
                    case = grid(5, dim, kind=kind, columns=3)
                    x = spsolve(case.a, case.b)
                    np.testing.assert_allclose(x, case.reference, rtol=1e-7, atol=1e-8)
                    if case.condition is not None:
                        eig = np.linalg.eigvalsh(case.a.toarray())
                        self.assertAlmostEqual(eig[-1] / eig[0] / case.condition, 1.0, places=9)

    def test_two_point_spectrum_and_iteration_limit(self):
        case = clustered(100)
        short = measure(case, "CPU-CG", 0, maxiter=1)
        self.assertEqual(short["capped"], 1)
        self.assertFalse(short["passed"])
        exact = measure(case, "CPU-CG", 0)
        self.assertEqual(exact["steps"], 2)
        self.assertTrue(exact["passed"])
        self.assertLess(exact["forward"], 1e-9)

    def test_same_equation_in_different_units(self):
        normal, scaled = grid(21), grid(21, kind="units")
        direct = measure(normal, "CPU-J", 0)
        jacobi = measure(scaled, "CPU-J", 0)
        self.assertTrue(direct["passed"] and jacobi["passed"])
        self.assertLess(abs(direct["steps"] - jacobi["steps"]), 4)
        self.assertFalse(measure(scaled, "CPU-CG", 0, maxiter=100)["passed"])

    def test_residual_does_not_control_weak_mode(self):
        row = measure(weak_mode(20), "CPU-J", 0)
        self.assertTrue(row["passed"])
        self.assertEqual(row["steps"], 1)
        self.assertGreater(row["forward"], 0.95)

    def test_multiple_rhs_uses_worst_column(self):
        case = grid(6, columns=3)
        x = case.reference.copy()
        x[:, 1] = 0
        self.assertAlmostEqual(errors(case, x)["residual"], 1.0)
        rows = list(bench(case, ["CPU-J", "SuperLU"], repeat=1))
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["passed"] for r in rows))

    @unittest.skipUnless(find_spec("pyamg"), "Optional PyAMG")
    def test_amg(self):
        self.assertTrue(measure(grid(20, kind="poisson"), "CPU-AMG", 0)["passed"])

    @unittest.skipUnless(find_spec("cupy"), "Optional CUDA")
    def test_graph_replays_fresh_right_hand_sides(self):
        import cupy

        from research.sparse_solvers.graph import graph_solver

        if not cupy.is_available():
            self.skipTest("No CUDA device")
        case = grid(8)
        with self.assertRaises(ValueError), graph_solver(case.a[:, :-1]):
            pass
        with graph_solver(case.a) as solve:
            with self.assertRaises(ValueError):
                solve(case.b, 1e-8, 1)
        with self.assertRaises(RuntimeError):
            solve(case.b[:, 0], 1e-8, 1)
        for method in ("GPU-J", "GPU-Graph"):
            row = measure(grid(20, columns=3), method, 0)
            self.assertTrue(row["passed"])
            self.assertLess(row["forward"], 1e-7)
