"""固定 V 循环 / Test the preconditioner separately from any custom PCG."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from nhp.fem.multigrid import _hierarchy, multigrid


def poisson(side):
    t = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(side, side))
    return sparse.kronsum(t, t, format="csr")


@unittest.skipUnless(find_spec("pyamg"), "Optional PyAMG")
class MultigridTests(unittest.TestCase):
    def test_block_spectrum_and_coordinate_rotation(self):
        from nhp.fem import PCG
        from nhp.fem._nodal import _damping

        # The same physical anisotropy in two frames. 同步变换候选和残差。
        k = poisson(8)
        d = np.diag([1.0, 10.0, 100.0])
        q = 2 * np.ones((3, 3)) / 3 - np.eye(3)
        t = np.kron(np.eye(64), q)
        b = np.tile(np.eye(3), (64, 1))
        a = sparse.kron(k, d, format="csr")
        rotated = sparse.kron(k, q @ d @ q.T, format="csr")
        rotated = (rotated + rotated.T) / 2
        # One identity block plus degree copies of -I/4. Split rows across batches.
        graph = a.tobsr(blocksize=(3, 3))
        degree = np.diff(graph.indptr) - 1
        linv = np.tile(np.linalg.inv(np.linalg.cholesky(4 * d)), (64, 1, 1))
        scale = (4 / 3) / (1 + degree * np.sqrt(3) / 4)
        assert_allclose(_damping(graph, linv, batch=3), scale, atol=1e-14)
        w = np.kron(np.diag(scale), np.linalg.inv(4 * d))
        a0 = a.toarray()
        root = np.sqrt(w)
        self.assertLessEqual(np.linalg.eigvalsh(root @ a0 @ root)[-1], 4 / 3)
        fine, coarse = _hierarchy(a, b, nodal=True)
        p = fine.P.toarray()
        transfer = (np.eye(len(b)) - w @ a0) @ p
        expected = 2 * w - w @ a0 @ w + transfer @ np.linalg.solve(coarse.A.toarray(), transfer.T)
        pcg = PCG(a, preconditioner="elastic-block", candidates=b)
        op = pcg.apply(np.eye(len(b)))
        assert_allclose(op, expected, atol=1e-13)
        self.assertGreater(np.linalg.eigvalsh(op)[0], 0)
        other = PCG(rotated, preconditioner="elastic-block", candidates=t @ b)
        r = np.random.default_rng(22).normal(size=(len(b), 4))[:, ::2]
        original = r.copy()
        assert_allclose(other.apply(t @ r), t @ pcg.apply(r), atol=1e-12)
        assert_allclose(other.apply(t @ r[:, 0]), t @ op @ r[:, 0], atol=1e-12)
        assert_array_equal(r, original)
        self.assertTrue(other.solve(t @ r[:, 0]).converged)
        for options in ({}, dict(nodal=True, additive=True)):
            with self.assertRaisesRegex(ValueError, "multiplicative"):
                multigrid(a, block=True, candidates=b, **options)

    def test_nodal_requires_complete_xyz_and_three_or_six_columns(self):
        for n, k in ((99, 1), (100, 3), (99, 4)):
            with self.assertRaisesRegex(ValueError, "xyz"):
                multigrid(sparse.eye(n, format="csr"), candidates=np.ones((n, k)), nodal=True)

    def test_two_level_formulas_and_unrepresented_node(self):
        from nhp.fem import PCG

        k = sparse.block_diag((poisson(8), sparse.eye(1)))
        a = sparse.kron(k, np.eye(3), format="csr")
        modes = np.tile(np.eye(3), (65, 1))
        fine, coarse = _hierarchy(a, modes, nodal=True)
        p = fine.P.toarray()
        assert_array_equal(p[-3:], 0)
        projected = p @ np.linalg.solve(coarse.A.toarray(), p.T)
        A = a.toarray()
        w = np.diag((4 / 3) / np.sum(abs(A), axis=1))
        left = np.eye(len(A)) - w @ A
        expected = {
            "elastic": 2 * w - w @ A @ w + left @ projected @ left.T,
            "elastic-additive": np.diag(1 / a.diagonal()) + 0.5 * projected,
        }
        rhs = np.random.default_rng(7).normal(size=(len(A), 4))[:, ::2]
        snapshot = rhs.copy()
        for method, matrix in expected.items():
            solver = PCG(a, preconditioner=method, candidates=modes)
            op = solver.apply(np.eye(len(A)))
            assert_allclose(op, matrix, atol=1e-13, rtol=1e-13)
            assert_allclose(op, op.T, atol=1e-13, rtol=0)
            self.assertGreater(np.linalg.eigvalsh(op)[0], 0)
            block = solver.apply(rhs)
            assert_allclose(block, matrix @ rhs, atol=1e-13)
            for i in range(rhs.shape[1]):
                assert_allclose(solver.apply(rhs[:, i]), block[:, i], atol=1e-13)
            self.assertFalse(np.shares_memory(block, rhs))
            assert_array_equal(rhs, snapshot)
            self.assertTrue(solver.solve(rhs[:, 0]).converged)
        with self.assertRaisesRegex(ValueError, "xyz"):
            PCG(a, preconditioner="elastic-additive")

    def test_additive_only_at_finest_level(self):
        a = sparse.kron(poisson(18), np.eye(3), format="csr")
        modes = np.tile(np.eye(3), (18**2, 1))
        levels = _hierarchy(a, modes, nodal=True)
        self.assertGreaterEqual(len(levels), 3)
        # Explicitly rebuild the coarse symmetric V-cycle, then add once.
        m = np.linalg.inv(levels[-1].A.toarray())
        for level in reversed(levels[1:-1]):
            p = level.P.toarray()
            k = level.A.toarray()
            k = (k + k.T) / 2
            w = np.diag((4 / 3) / np.sum(abs(k), axis=1))
            q = (np.eye(len(k)) - w @ k) @ p
            m = 2 * w - w @ k @ w + q @ m @ q.T
        p = levels[0].P
        b = np.random.default_rng(16).standard_normal((a.shape[0], 2))
        expected = b / a.diagonal()[:, None] + 0.5 * (p @ (m @ (p.T @ b)))
        apply = multigrid(a, candidates=modes, nodal=True, additive=True)
        assert_allclose(apply(b), expected, atol=1e-12, rtol=1e-12)

    @unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem")
    def test_rotated_beam_preserves_tip_and_directional_support(self):
        from research.sparse_solvers.elasticity import beam, rotate
        from research.sparse_solvers.solvers import elasticity_methods, measure

        original, _ = beam(8, 2, 3, False, poisson=0.46)
        system, modes = beam(8, 2, 3, False, poisson=0.46, foundation=100)
        delta = system.a - original.a
        assert_allclose(delta.diagonal(), np.tile([100, 0, 0], 72))
        self.assertEqual(delta.nnz, 72)
        rotated, candidates = rotate(system, modes, 45)
        assert_allclose(rotated.a @ rotated.reference, rotated.b, atol=1e-11)
        assert_allclose(rotated.observer @ rotated.reference, system.observer @ system.reference)
        assert_allclose(candidates.T @ rotated.b, modes.T @ system.b, atol=1e-13)
        self.assertEqual(
            elasticity_methods("cpu", False, True)[-2:], ["CPU-Damped3", "CPU-Damped6"]
        )
        for name in ("CPU-Damped3", "CPU-Damped6"):
            row = measure(rotated, name, 1, modes=candidates, rtol=1e-9)
            self.assertTrue(row["passed"])
            self.assertLess(row["output"], 1e-6)
            self.assertLess(row["corrected_output"], 1e-9)
        with self.assertRaises(ValueError):
            beam(8, 2, 3, False, foundation=-1)

    @unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem")
    def test_elastic_modes_and_independent_tip_displacement(self):
        from research.sparse_solvers.schur import beam
        from research.sparse_solvers.solvers import measure

        system, modes = beam(8, 2, 3, False)
        before = system.a.copy()
        for k in (3, 6):
            method = f"CPU-Elastic{k}"
            row = measure(system, method, 1, modes=modes)
            self.assertTrue(row["passed"])
            self.assertLess(row["output"], 1e-6)
            self.assertFalse(measure(system, method, 1, modes=modes, maxiter=1)["passed"])
        self.assertEqual((before - system.a).nnz, 0)
        with self.assertRaises(ValueError):
            measure(system, "CPU-Elastic6", 1, modes=modes[:, :3])

    @unittest.skipUnless(find_spec("cupy") and find_spec("skfem"), "Optional CUDA H8")
    def test_nodal_device_matches_host(self):
        import cupy as cp

        from nhp.fem import PCG
        from research.sparse_solvers.schur import beam

        if not cp.is_available():
            self.skipTest("No CUDA device")
        system, modes = beam(8, 2, 1, True)
        b = system.b[:, 0]
        for k, method in (
            (3, "elastic"),
            (6, "elastic"),
            (3, "elastic-additive"),
            (6, "elastic-additive"),
            (3, "elastic-block"),
            (6, "elastic-block"),
        ):
            options = dict(preconditioner=method, candidates=modes[:, :k])
            cpu = PCG(system.a, **options)
            gpu = PCG(system.a, cuda=True, **options)
            assert_allclose(gpu.apply(cp.asarray(b)).get(), cpu.apply(b), rtol=1e-10, atol=1e-10)
            assert_allclose(gpu.apply(cp.asarray(modes)).get(), cpu.apply(modes), atol=1e-10)
            out = gpu.solve(b)
            self.assertTrue(out.converged)
            assert_allclose(out.x, cpu.solve(b).x, rtol=1e-5, atol=1e-5)

    def test_exact_small_system_and_invalid_inputs(self):
        a = poisson(4)
        m = multigrid(a)
        r = np.arange(16, dtype=float)
        assert_allclose(m(r), np.linalg.solve(a.toarray(), r), rtol=1e-12)
        assert_allclose(multigrid(a, additive=True)(r), m(r), rtol=1e-12)
        assert_allclose(m(r[:, None]), m(r)[:, None], atol=1e-12)
        with self.assertRaises(TypeError):
            m(r[None, :])
        with self.assertRaises(ValueError):
            multigrid(a, candidates=np.ones((15, 2)))
        with self.assertRaises(ValueError):
            multigrid(sparse.triu(a, format="csr"))
        with self.assertRaises(ValueError):
            multigrid(-a)

    def test_fixed_symmetric_positive_operator(self):
        a = poisson(12)
        n = a.shape[0]
        b = np.column_stack((np.ones(n), np.linspace(-1, 1, n)))
        r = np.random.default_rng(4).normal(size=n)
        with patch("numpy.random.rand", side_effect=AssertionError("random spectral estimate")):
            m = multigrid(a, candidates=b)
            assert_array_equal(m(r), multigrid(a, candidates=b)(r))
        # 逐列还原小算子的矩阵 / Check all directions, not just one quadratic form.
        dense = np.column_stack([m(e) for e in np.eye(n)])
        assert_allclose(dense, dense.T, atol=1e-13, rtol=0)
        assert_allclose(dense @ r, m(r), atol=1e-13, rtol=0)
        assert_allclose(dense @ b, m(b), atol=1e-12, rtol=0)
        self.assertGreater(np.linalg.eigvalsh(dense)[0], 0)

    def test_locally_absent_modes(self):
        a = sparse.kron(poisson(12), np.eye(2), format="csr")
        modes = np.tile(np.eye(2), (144, 1))
        m = multigrid(a, candidates=modes)
        x = m(modes[:, 0])
        self.assertGreater(modes[:, 0] @ x, 0)
        assert_array_equal(x[1::2], 0)

    def test_shared_fine_graph_matches_default_strength_and_preserves_csr(self):
        from pyamg import smoothed_aggregation_solver

        from nhp.fem import PCG

        def original(a, **kwargs):
            kwargs.pop("strength")
            return smoothed_aggregation_solver(a.copy(), **kwargs)

        a = sparse.block_diag((poisson(18), sparse.eye(3)), format="csr")
        r = np.random.default_rng(2).normal(size=a.shape[0])
        for explicit_zero in (False, True):
            if explicit_zero:
                a.setdiag(np.zeros(a.shape[0] - 2), k=2)
                a.setdiag(np.zeros(a.shape[0] - 2), k=-2)
                a.sort_indices()
            raw = a.copy()
            with patch("pyamg.smoothed_aggregation_solver", side_effect=original):
                ref = multigrid(a)(r)
            solver = PCG(a, preconditioner="amg")
            assert_allclose(solver.apply(r), ref, rtol=1e-13, atol=1e-13)
            for matrix in (a, solver.host):
                assert_array_equal(matrix @ r, raw @ r)
                self.assertEqual(matrix.nnz, raw.nnz)

    def test_multilevel_convergence(self):
        a = poisson(32)
        b = np.random.default_rng(43).normal(size=a.shape[0])

        def steps(preconditioner):
            history = []
            x, status = cg(a, b, M=preconditioner, rtol=1e-10, callback=lambda _: history.append(1))
            self.assertEqual(status, 0)
            self.assertLess(np.linalg.norm(b - a @ x) / np.linalg.norm(b), 1.1e-10)
            return len(history)

        m = LinearOperator(a.shape, matvec=multigrid(a), dtype=float)
        self.assertLess(steps(m), steps(None) // 2)

    @unittest.skipUnless(find_spec("cupy"), "Optional CuPy")
    def test_device_cycle_matches_cpu(self):
        import cupy as cp

        if not cp.is_available():
            self.skipTest("No CUDA device")
        a = poisson(32)
        r = np.random.default_rng(9).normal(size=a.shape[0])
        apply = multigrid(a, cuda=True)
        with self.assertRaises(TypeError):
            apply(r)
        result = apply(cp.asarray(r))
        self.assertIsInstance(result, cp.ndarray)
        assert_allclose(result.get(), multigrid(a)(r), rtol=1e-11, atol=1e-12)
