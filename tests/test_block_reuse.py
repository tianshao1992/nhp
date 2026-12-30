"""Reuse a response basis only when every new load is already in equilibrium."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from nhp.fem import PCG, accurate_residual, block_pcg


def chain(n):
    a = sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    b = np.zeros((n, 2))
    b[0, 0] = b[-1, 1] = 1.0
    t = np.arange(1, n + 1)[:, None] / (n + 1)
    return a, b, np.hstack([1 - t, t])


class ReuseTests(unittest.TestCase):
    def same_path(self, left, right):
        for name in ("steps", "converged", "restarts"):
            self.assertEqual(getattr(left, name), getattr(right, name))
        for name in ("x", "residual", "scaled_residual"):
            assert_array_equal(getattr(left, name), getattr(right, name))

    def test_response_span_handles_signed_weak_dependent_and_zero_columns(self):
        a, ref, sol = chain(60)
        hist = np.array([[1.0, 0, 0, -2.0], [0.0, 2.0**-100, 0, 0]])
        target = np.array([[1.25, 0.0, 0.0], [-0.1, -(2.0**-96), 0.0]])
        loads, states, b = ref @ hist, sol @ hist, ref @ target
        states[:, 2] = 5.0
        for block in (loads, states, b):
            block.flags.writeable = False
        got = block_pcg(PCG(a), b, reuse=(loads, states), maxiter=1)
        self.assertTrue(got.converged)
        self.assertEqual(got.steps, 0)
        assert_allclose(got.x, sol @ target, rtol=1e-12)
        assert_array_equal(got.x[:, 2], 0.0)
        self.assertFalse(np.shares_memory(got.x, states))
        r = accurate_residual(a, got.x, b)
        for j in (0, 1):
            self.assertLess(np.linalg.norm(r[:, j]) / np.linalg.norm(b[:, j]), 1e-12)

    def test_preserve_two_search_directions_if_only_one_column_would_lock(self):
        a, b, x = chain(120)
        solver = PCG(a)
        new = b.copy()
        new[-2, 1] = 0.02
        cold = block_pcg(solver, new, maxiter=65)
        prior = block_pcg(solver, new, x0=x, maxiter=65)
        got = block_pcg(solver, new, reuse=(b, x), maxiter=65)
        self.assertTrue(cold.converged)
        self.assertFalse(prior.converged)
        self.same_path(cold, got)
        self.assertLess(np.linalg.norm(accurate_residual(a, got.x, new)), 1e-10)

    def test_weak_difference_between_two_good_solutions_must_be_checked(self):
        a = sparse.eye(2, format="csr")
        solver = PCG(a)
        b = np.array([[1.0, 1.0], [0.0, 2.0**-24]])
        x = b.copy()
        x[0, 1] += 2.0**-30
        self.assertEqual(block_pcg(solver, b, x0=x).steps, 0)
        small = b[:, 1:] - b[:, :1]
        blind = x[:, 1:] - x[:, :1]
        self.assertEqual(np.linalg.norm(small - blind) / np.linalg.norm(small), 1 / 64)
        got = block_pcg(solver, small, reuse=(b, x))
        self.assertEqual(got.steps, 1)
        assert_array_equal(got.x, small)

    def test_check_both_norms_even_if_the_load_is_identical(self):
        a = sparse.diags([2.0**64, 1.0], format="csr")
        x = np.array([[2.0**-32, 2.0**-64], [1.0, 1.0]])
        for j in range(2):
            b = a @ x[:, [j]]
            guess = np.diag(np.diag(x))[:, [j]]
            result = block_pcg(PCG(a), b, reuse=(b, guess), maxiter=1)
            self.assertEqual(result.steps, 1)
            self.assertTrue(result.converged)
            self.same_path(result, block_pcg(PCG(a), b, maxiter=1))
            assert_allclose(result.x, x[:, [j]], rtol=2e-15, atol=0)

    def test_matrix_change_and_partial_budget_retain_coarse_cold_path(self):
        a, b, x = chain(60)
        solver = PCG(a * 2, coarse=np.ones((60, 1)))
        for maxiter in [1, 60]:
            base = block_pcg(solver, b, maxiter=maxiter)
            got = block_pcg(solver, b, reuse=(b, x), maxiter=maxiter)
            self.same_path(base, got)
            self.assertEqual(got.converged, maxiter > 1)

    def test_out_of_range_prediction_and_absent_loads_fall_back(self):
        a, b, x = chain(12)
        solver = PCG(a)
        base = block_pcg(solver, b)
        for loads, solutions in (
            (np.zeros_like(b), x),
            (b * 2.0**-500, x * 2.0**600),
            (b, np.full_like(b, np.finfo(float).max)),
        ):
            with np.errstate(over="raise", invalid="raise"):
                self.same_path(base, block_pcg(solver, b, reuse=(loads, solutions)))

    def test_invalid_history_is_not_silently_ignored(self):
        a, b, x = chain(8)
        solver = PCG(a)
        for pair in (
            (x,),
            (b.ravel(), x.ravel()),
            (b, x[:, :1]),
            (b[:-1], x[:-1]),
            (b[:, :0], x[:, :0]),
            (b * 1j, x),
            (b, x * np.nan),
            (b, x.astype(bool)),
        ):
            with self.assertRaises(ValueError):
                block_pcg(solver, b, reuse=pair)
        with self.assertRaises(ValueError):
            block_pcg(solver, b, x0=x, reuse=(b, x))

    def test_single_mode_is_a_counterexample_to_always_discarding_partial_fits(self):
        from research.sparse_solvers.load_reuse import bar, compare

        with self.assertRaises(ValueError):
            bar(0)
        table = {(key, policy): steps for key, policy, steps, _ in compare(120)}
        self.assertEqual(len(table), 9)
        self.assertEqual(table["span", "reuse"], 0)
        self.assertGreater(table["local", "warm"], table["local", "reuse"])
        self.assertEqual(table["mode", "warm"], 1)
        for name in ("mode", "local"):
            self.assertEqual(table[name, "cold"], table[name, "reuse"])
            self.assertGreater(table[name, "cold"], 1)

    def test_prediction_and_cold_fallback_on_gpu(self):
        try:
            import cupy
        except ImportError:
            self.skipTest("Optional CuPy required")
        if not cupy.is_available():
            self.skipTest("No CUDA device")
        a, b, x = chain(48)
        solver = PCG(a, cuda=True)
        same = block_pcg(solver, b * -3, reuse=(b, x))
        self.assertEqual(same.steps, 0)
        new = b.copy()
        new[-2, 1] += 0.02
        base = block_pcg(solver, new)
        result = block_pcg(solver, new, reuse=(b, x))
        self.assertTrue(result.converged)
        self.assertEqual(result.steps, base.steps)
        self.assertGreater(result.steps, 0)
        assert_allclose(result.x, base.x, atol=1e-10, rtol=1e-10)
