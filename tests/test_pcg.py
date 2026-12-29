"""PCG acceptance on independent equations and known modal responses."""

import unittest
from importlib.util import find_spec

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from nhp.fem import PCG, SchurPCG, rigid_body_modes
from research.sparse_solvers.solvers import measure
from research.sparse_solvers.systems import System, grid, weak_mode


class CheckedPCGTests(unittest.TestCase):
    def test_finite_working_matrix_when_sums_and_norms_overflow(self):
        for skew in (1e-13, 0.4):
            a = sparse.csr_matrix([[1.5, 0.25], [0.25 + skew, 1.3]]) * 1e308
            if skew > 1e-12:
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    PCG(a)
                with self.assertRaisesRegex(ValueError, "symmetric"):
                    SchurPCG(a, [-1, 0])
                continue
            solver = PCG(a)
            reduced = SchurPCG(a, [-1, 0])
            ref = a.toarray() / 1e308
            assert_array_equal(solver.host.data, a.data)
            assert_array_equal(reduced.host.data, a.data)
            assert_allclose(solver.a.toarray() / 1e308, (ref + ref.T) / 2, rtol=1e-15)
            assert_array_equal(reduced.boundary.diagonal(), a.diagonal()[:1])

    def test_nodal_preconditioner_preserves_each_triple_and_load(self):
        local = np.array([[4, 1, 2], [1, 3, 0], [2, 0, 4]], dtype=float)
        base = sparse.block_diag([local, 3 * local]).tocsr()
        b = np.arange(12.0).reshape(6, 2)
        # The cross-node entry sits on diagonal(1), outside both 3x3 blocks.
        a = base + sparse.csr_matrix(([0.5, 0.5], ([2, 3], [3, 2])), shape=(6, 6))
        solver = PCG(a, preconditioner="nodal3")
        for rhs in (b, b[:, 0]):
            assert_allclose(solver.apply(rhs), np.linalg.solve(base.toarray(), rhs), atol=1e-14)
        out = solver.solve(b[:, 0])
        self.assertTrue(out.converged)
        assert_allclose(a @ out.x, b[:, 0], atol=1e-13)
        self.assertEqual(PCG(base, preconditioner="nodal3").solve(b[:, 0]).steps, 1)
        with self.assertRaisesRegex(ValueError, "triples"):
            PCG(sparse.eye(5), preconditioner="nodal3")
        with self.assertRaises(np.linalg.LinAlgError):
            PCG(sparse.csr_matrix([[1, 2, 0], [2, 1, 0], [0, 0, 1]]), preconditioner="nodal3")

    @unittest.skipUnless(find_spec("cupy"), "Optional CUDA")
    def test_nodal_gpu(self):
        import cupy

        if not cupy.is_available():
            self.skipTest("No CUDA device")
        model = grid(9, columns=2)
        row = measure(model, "GPU-Nodal", 1)
        self.assertTrue(row["passed"])
        self.assertLess(row["forward"], 1e-7)

    def test_reuse_warm_start_and_zero_load(self):
        model = grid(10, columns=2)
        solver = PCG(model.a)
        for b, ref in zip(model.b.T, model.reference.T, strict=True):
            original = b.copy()
            solution = solver.solve(b, rtol=1e-11)
            self.assertTrue(solution.converged)
            assert_allclose(solution.x, ref, atol=1e-10)
            self.assertEqual(solver.solve(b, x0=solution.x).steps, 0)
            zero = solver.solve(b * 0, x0=solution.x)
            self.assertTrue(zero.converged)
            assert_array_equal(zero.x, 0)
            assert_allclose(solution.x, ref, atol=1e-10)
            assert_array_equal(b, original)

    def test_raw_residual_can_pass_while_scaled_equations_fail(self):
        a = sparse.csr_matrix([[1e12, 1e3], [1e3, 1.0]])
        b = np.array([1e12, 0.0])
        solver = PCG(a)
        short = solver.solve(b, maxiter=1)
        self.assertLess(short.residual, 1e-8)
        self.assertGreater(short.scaled_residual, 1e-5)
        self.assertFalse(short.converged)
        self.assertTrue(solver.solve(b, scaled_rtol=0.01, maxiter=1).converged)
        ref = np.linalg.solve(a.toarray(), b)
        assert_allclose(solver.solve(b).x, ref, rtol=1e-12)
        model = System("scaled", a, b[:, None], ref[:, None])
        self.assertFalse(measure(model, "CPU-Checked", 1, maxiter=1)["passed"])

    def test_restart_on_original_matrix_after_assembly_roundoff(self):
        # The symmetric working matrix differs slightly from the assembled one.
        a = sparse.csr_matrix([[1.0, 1e-13], [0.0, 1.0]])
        b = np.array([1.0, 1.0])
        history = []
        result = PCG(a).solve(b, rtol=1e-14, callback=lambda step, r: history.append((step, r)))
        self.assertEqual([i for i, _ in history], list(range(1, result.steps + 1)))
        self.assertLess(history[0][1], 1e-14)
        self.assertTrue(result.converged)
        self.assertGreater(result.restarts, 0)
        assert_allclose(a @ result.x, b, atol=1e-14, rtol=0)

    def test_known_soft_mode_recovers_displacement_despite_tiny_load(self):
        model = weak_mode(30)
        u = np.sin(np.arange(1, 31) * np.pi / 31)
        z = np.outer(u, u).ravel()
        b, ref = model.b[:, 0], model.reference[:, 0]
        raw = PCG(model.a).solve(b)
        enriched = PCG(model.a, coarse=z).solve(b)
        self.assertTrue(raw.converged and enriched.converged)
        self.assertGreater(np.linalg.norm(raw.x - ref) / np.linalg.norm(ref), 0.95)
        self.assertLess(np.linalg.norm(enriched.x - ref) / np.linalg.norm(ref), 1e-6)

    def test_multicolumn_balancing_and_dependent_modes(self):
        a = grid(5).a
        z = np.random.default_rng(1).normal(size=(25, 2)) * [1e-15, 1e10]
        solver = PCG(a, coarse=z)
        b = np.arange(25.0)
        result = solver.solve(b, rtol=1e-12)
        self.assertTrue(result.converged)
        assert_allclose(result.x, np.linalg.solve(a.toarray(), b), atol=1e-10)
        with self.assertRaisesRegex(ValueError, "Dependent"):
            PCG(sparse.eye(2), coarse=np.ones((2, 2)))

    def test_invalid_input_and_negative_curvature(self):
        a = sparse.eye(2)
        for matrix in (a * 1j, -a, sparse.csr_matrix([[1.0, 1.0], [0.0, 1.0]]), np.eye(2)):
            with self.assertRaises(ValueError):
                PCG(matrix)
        for kwargs in (dict(coarse=[1]), dict(candidates=[1, 2]), dict(coarse=[0, 0])):
            with self.assertRaises(ValueError):
                PCG(a, **kwargs)
        for b in ([np.nan, 1], [1j, 0], [[1], [2]]):
            with self.assertRaises(ValueError):
                PCG(a).solve(b)
        for kwargs in (dict(maxiter=0), dict(maxiter=1.5), dict(rtol=1), dict(scaled_rtol=0)):
            with self.assertRaises(ValueError):
                PCG(a).solve([1, 2], **kwargs)
        with self.assertRaisesRegex(ArithmeticError, "Rescale"):
            PCG(a).solve([1e-160, 2e-160])
        with self.assertRaisesRegex(ArithmeticError, "breakdown"):
            PCG(sparse.csr_matrix([[1, 2], [2, 1]])).solve([1, -1])

    def test_rigid_motions_preserve_all_distances_to_first_order(self):
        nodes = np.vstack([np.zeros(3), np.eye(3)])
        modes = rigid_body_modes(nodes)
        self.assertEqual(np.linalg.matrix_rank(modes), 6)
        assert_allclose(modes, rigid_body_modes(3 * nodes + 2), atol=1e-14)
        for v in modes.T:
            displacement = v.reshape(-1, 3)
            for p, u in zip(nodes, displacement, strict=True):
                assert_allclose(((nodes - p) * (displacement - u)).sum(axis=1), 0, atol=1e-14)
        with self.assertRaises(ValueError):
            rigid_body_modes(np.ones((2, 3)))

    @unittest.skipUnless(find_spec("pyamg"), "Optional PyAMG")
    def test_v_cycle_on_multiple_loads(self):
        case = grid(30, kind="poisson", columns=2)
        row = measure(case, "CPU-V", 1, maxiter=50)
        self.assertTrue(row["passed"])
        self.assertLess(row["forward"], 1e-7)

    @unittest.skipUnless(find_spec("cupy") and find_spec("pyamg"), "Optional CUDA + PyAMG")
    def test_gpu_correction_matches_independent_reference(self):
        import cupy

        if not cupy.is_available():
            self.skipTest("No CUDA device")
        # A long hub row has a trustworthy uniform warm start. Recheck
        # both the initial trial and the GPU iterate on the original host CSR.
        n, c, h = 128, 0.1, 3e-8
        hub = np.diag(np.r_[n * c, np.full(n, c)] + h)
        hub[0, 1:] = hub[1:, 0] = -c
        load = np.full(n + 1, h)
        star = PCG(sparse.csr_matrix(hub), cuda=True)
        self.assertEqual(star.solve(load, x0=np.ones(n + 1)).steps, 0)
        cold = star.solve(load)
        self.assertTrue(cold.converged)
        self.assertLessEqual(cold.residual, 1e-8)
        assert_allclose(cold.x, 1.0, atol=1e-8, rtol=0)
        case = grid(25, kind="poisson")
        solver = PCG(case.a, preconditioner="amg", coarse=np.ones(625), cuda=True)
        result = solver.solve(case.b[:, 0], rtol=1e-10)
        self.assertTrue(result.converged)
        assert_allclose(result.x, case.reference[:, 0], atol=1e-8)
