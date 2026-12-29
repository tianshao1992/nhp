"""Independent checks for a shared block space and per-column termination."""

import unittest
from importlib.util import find_spec
from math import hypot

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from nhp.fem.block import block_pcg
from nhp.fem.pcg import PCG


def chain(n):
    return sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")


class BlockPCGTests(unittest.TestCase):
    def test_two_loads_share_search_directions(self):
        a = chain(4)
        b = np.eye(4)[:, [0, 3]]
        solver = PCG(a)
        self.assertFalse(solver.solve(b[:, 0], maxiter=2).converged)
        result = block_pcg(solver, b, maxiter=2)
        self.assertTrue(result.converged)
        self.assertEqual(result.steps, 2)
        assert_allclose(a @ result.x, b, atol=1e-14)

    def test_dependent_zero_and_weak_loads(self):
        a = chain(31)
        u, v, w = np.random.default_rng(1).normal(size=(3, 31))
        b = np.column_stack((u, 2 * u, u + 1e-8 * v, w * 1e-30, 0 * v))
        original = b.copy()
        solver = PCG(a)
        result = block_pcg(solver, b, rtol=1e-11)
        self.assertTrue(result.converged)
        assert_array_equal(b, original)
        assert_array_equal(result.x[:, -1], 0)
        assert_array_equal(result.residual[-1], 0)
        ref = np.linalg.solve(a.toarray(), b)
        scale = np.linalg.norm(ref[:, :-1], axis=0)
        assert_allclose(result.x[:, :-1] / scale, ref[:, :-1] / scale, atol=1e-10)
        self.assertEqual(block_pcg(solver, b * 0).steps, 0)

    def test_column_checks_and_original_matrix_restart(self):
        a = sparse.csr_matrix([[1e12, 1e3], [1e3, 1.0]])
        b = np.array([[1e12, 0], [0, 0]])
        short = block_pcg(PCG(a), b, maxiter=1)
        self.assertFalse(short.converged)
        self.assertLess(short.residual[0], 1e-8)
        self.assertGreater(short.scaled_residual[0], 1e-5)
        almost = sparse.csr_matrix([[1.0, 1e-13], [0.0, 1.0]])
        result = block_pcg(PCG(almost), np.ones((2, 1)), rtol=1e-14)
        self.assertGreater(result.restarts, 0)
        self.assertTrue(result.converged)
        assert_allclose(almost @ result.x, 1, rtol=0, atol=1e-14)

    def test_exact_coarse_correction(self):
        a = chain(10)
        basis = np.eye(10)[:, :2]
        result = block_pcg(PCG(a, coarse=basis), a @ basis)
        self.assertEqual(result.steps, 0)
        assert_allclose(result.x, basis, atol=1e-14)

    def test_weighted_defect_survives_change_of_stiffness_units(self):
        b = np.array([[1.0, 0.0, -2.0], [0.0, 0.0, 0.0]])
        for units in (1.0, 1e300):
            a = sparse.csr_matrix([[1.0, 1e-23], [1e-23, 1e-20]]) * units
            solver = PCG(a)
            short = block_pcg(solver, b, maxiter=1, rtol=1e-14)
            self.assertFalse(short.converged)
            self.assertLess(short.residual.max(), 1e-14)
            self.assertEqual(short.scaled_residual[1], 0)
            for j in (0, 2):
                r = b[:, j] - a @ short.x[:, j]
                ref = hypot(*(solver.scale * r)) / hypot(*(solver.scale * b[:, j]))
                self.assertGreater(ref, 9e-14)
                assert_allclose(short.scaled_residual[j], ref, rtol=1e-12)
            out = block_pcg(solver, b, maxiter=2, rtol=1e-14)
            self.assertTrue(out.converged)
            assert_allclose(out.x * units, [[1, 0, -2], [-1e-3, 0, 2e-3]], rtol=1e-10)

    def test_weighted_load_norm_larger_than_square_root_of_max(self):
        a = sparse.csr_matrix([[1e-308, 5e-309], [5e-309, 1e-308]])
        b = np.array([[1.0, 0.0, -0.25], [1.0, 0.0, -0.25]])
        with np.errstate(over="raise", invalid="raise"):
            out = block_pcg(PCG(a), b, maxiter=1)
        self.assertTrue(out.converged)
        assert_allclose(out.x * 1e-308, b * (2 / 3), rtol=1e-14)
        with self.assertRaisesRegex(ArithmeticError, "Rescale"):
            block_pcg(PCG(a), b * 1e300)

    @unittest.skipUnless(find_spec("pyamg"), "Optional PyAMG")
    def test_multilevel_block_with_balancing(self):
        a = chain(144)
        b = np.random.default_rng(2).normal(size=(144, 3))
        solver = PCG(a, preconditioner="amg", coarse=np.ones(144))
        result = block_pcg(solver, b, rtol=1e-10, maxiter=80)
        self.assertTrue(result.converged)
        assert_allclose(a @ result.x, b, atol=2e-9)

    def test_invalid_inputs_and_nonpositive_curvature(self):
        solver = PCG(chain(2))
        for bad in ([1, 2], [[1]], [[], []], [[1j], [0]], [[np.nan], [1]]):
            with self.assertRaises(ValueError):
                block_pcg(solver, bad)
        for options in ({"rtol": 1}, {"maxiter": True}, {"maxiter": 0}):
            with self.assertRaises(ValueError):
                block_pcg(solver, np.eye(2), **options)
        indefinite = sparse.csr_matrix([[1, 2], [2, 1]])
        with self.assertRaisesRegex(ArithmeticError, "breakdown"):
            block_pcg(PCG(indefinite), np.eye(2))

    @unittest.skipUnless(find_spec("cupy") and find_spec("pyamg"), "Optional CUDA + PyAMG")
    def test_gpu_dependent_loads_and_rank_one(self):
        import cupy

        if not cupy.is_available():
            self.skipTest("No CUDA device")
        a = chain(360)
        first, second = np.random.default_rng(12).normal(size=(2, 360))
        for pre in ("jacobi", "amg"):
            solver = PCG(a, cuda=True, preconditioner=pre)
            for b in (np.c_[first, -first, second], np.c_[first, first, 0 * first]):
                out = block_pcg(solver, b, rtol=1e-9)
                self.assertTrue(out.converged)
                assert_allclose(a @ out.x, b, atol=2e-8)
