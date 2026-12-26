"""固定 V 循环 / Test the preconditioner separately from any custom PCG."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg

from nhp.fem.multigrid import multigrid


def poisson(side):
    t = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(side, side))
    return sparse.kronsum(t, t, format="csr")


@unittest.skipUnless(find_spec("pyamg"), "Optional PyAMG")
class MultigridTests(unittest.TestCase):
    def test_nodal_requires_complete_xyz_and_three_or_six_columns(self):
        for n, k in ((99, 1), (100, 3), (99, 4)):
            with self.assertRaisesRegex(ValueError, "xyz"):
                multigrid(sparse.eye(n, format="csr"), candidates=np.ones((n, k)), nodal=True)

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
        for k in (3, 6):
            options = dict(preconditioner="elastic", candidates=modes[:, :k])
            cpu = PCG(system.a, **options)
            gpu = PCG(system.a, cuda=True, **options)
            assert_allclose(gpu.apply(cp.asarray(b)).get(), cpu.apply(b), rtol=1e-10, atol=1e-10)
            out = gpu.solve(b)
            self.assertTrue(out.converged)
            assert_allclose(out.x, cpu.solve(b).x, rtol=1e-5, atol=1e-5)

    def test_exact_small_system_and_invalid_inputs(self):
        a = poisson(4)
        m = multigrid(a)
        r = np.arange(16, dtype=float)
        assert_allclose(m(r), np.linalg.solve(a.toarray(), r), rtol=1e-12)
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
