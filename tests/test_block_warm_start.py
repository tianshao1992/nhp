"""Check warm blocks against the original physical loads, including zero columns."""

import unittest
from importlib.util import find_spec

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from nhp.fem import PCG, block_pcg


def separated_loads():
    a = sparse.csr_matrix([[1, 0, 0], [0, 1, -0.5], [0, -0.5, 1]])
    x = np.array([[0, 0, 0], [2, -1, 0], [1, -0.5, 0]])
    x0 = np.array([[2**27, -(2**26), 0], [0, 0, 0], [0, 0, 0]])
    return a, x, x0


class WarmBlockTests(unittest.TestCase):
    def test_correction_convergence_does_not_certify_the_solution(self):
        a, x, x0 = separated_loads()
        solver, b = PCG(a), a @ x
        # The correction has a much larger denominator than the original loads.
        correction = block_pcg(solver, b - a @ x0, maxiter=1)
        self.assertTrue(correction.converged)
        r = b - a @ (x0 + correction.x)
        self.assertGreater(np.linalg.norm(r[:, 0]) / np.linalg.norm(b[:, 0]), 0.4)
        short = block_pcg(solver, b, x0=x0, maxiter=1)
        self.assertFalse(short.converged)
        assert_allclose(short.residual, [0.5, 0.5, 0], atol=1e-12)
        assert_allclose(short.scaled_residual, short.residual)
        result = block_pcg(solver, b, x0=x0, maxiter=12)
        self.assertTrue(result.converged)
        assert_allclose(result.x, x, atol=1e-10)

    def test_lost_unit_after_adding_the_correction_requires_restart(self):
        solver = PCG(sparse.eye(2))
        b = np.array([[1.0, 0.0], [0.0, 0.0]])
        for exponent in (54, 550):  # The second defect would overflow a naive Gram matrix.
            x0 = b * (2.0**exponent)
            with self.subTest(exponent=exponent), np.errstate(over="raise", invalid="raise"):
                short = block_pcg(solver, b, x0=x0, maxiter=1)
                self.assertFalse(short.converged)
                assert_array_equal(short.residual, [1, 0])
                result = block_pcg(solver, b, x0=x0, maxiter=2)
                self.assertTrue(result.converged)
                self.assertEqual(result.restarts, 1)
                assert_array_equal(result.x, b)

    def test_weighted_and_unweighted_decisions_are_both_required(self):
        a = sparse.diags([2.0**64, 1.0], format="csr")
        x = np.array([[2.0**-32, 2.0**-64], [1.0, 1.0]])
        x0 = np.diag(np.diag(x))
        # Column 0 passes only the raw check. Column 1 passes only the scaled check.
        for j in (0, 1):
            initial = x0[:, [j]]
            result = block_pcg(PCG(a), a @ x[:, [j]], x0=initial, maxiter=1)
            self.assertTrue(result.converged)
            self.assertEqual(result.steps, 1)
            assert_array_equal(result.x, x[:, [j]])

    def test_exact_weak_and_zero_columns_do_not_change_inputs(self):
        a, x, _ = separated_loads()
        x[:, 1] *= 2.0**-80
        b = a @ x
        x0 = x.copy()
        x0[:, -1] = 42
        b.flags.writeable = x0.flags.writeable = False
        result = block_pcg(PCG(a), b, x0=x0)
        self.assertTrue(result.converged)
        self.assertEqual(result.steps, 0)
        self.assertFalse(np.shares_memory(result.x, x0))
        assert_array_equal(result.x, x)
        assert_array_equal(result.residual, 0)
        assert_array_equal(result.scaled_residual, 0)
        x1 = x0.copy()
        x1[:, 1] = 0
        result = block_pcg(PCG(a), b, x0=x1)
        self.assertTrue(result.converged)
        assert_array_equal(result.x[:, [0, 2]], x[:, [0, 2]])
        assert_allclose(result.x[:, 1] * 2.0**80, [0, -1, -0.5], atol=1e-12)

    def test_coarse_projection_retains_the_complement(self):
        a = sparse.diags([4.0, 1.0], format="csr")
        b = np.array([[4, 8, 0], [0, 1, 0]])
        solver = PCG(a, coarse=[0, 1])
        result = block_pcg(solver, b, x0=[[1, 2, 7], [1, 0, 7]])
        self.assertTrue(result.converged)
        self.assertEqual(result.steps, 0)
        assert_array_equal(a @ result.x, b)

    def test_weak_column_with_misscaled_guess_survives_restart(self):
        a = sparse.diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(3, 3), format="csr")
        v, w, u = np.random.default_rng(501).integers(-12, 13, size=(3, 3))
        x = np.column_stack([v, -(2.0**-45) * v, w * 2.0**20, w, u, 0 * v])
        x0 = x / 2
        x0[:, 1], x0[:, 2], x0[:, 5] = u, x[:, 2], v
        result = block_pcg(PCG(a), a @ x, x0=x0, maxiter=12)
        self.assertTrue(result.converged)
        assert_array_equal(result.x[:, 5], 0)
        assert_allclose(result.x[:, 1] * 2.0**45, -v, atol=1e-7, rtol=1e-8)
        assert_allclose(result.x[:, [0, 2, 3, 4]], x[:, [0, 2, 3, 4]], atol=1e-7, rtol=1e-8)

    def test_zero_guess_preserves_cold_path(self):
        a, x, _ = separated_loads()
        for basis in (None, [1, 1, 1]):
            solver, b = PCG(a, coarse=basis), a @ x
            cold = block_pcg(solver, b)
            for guess in (None, np.zeros_like(b)):
                trial = block_pcg(solver, b, x0=guess)
                for field, value in vars(cold).items():
                    assert_array_equal(getattr(trial, field), value)

    def test_stagnation_at_unrepresentable_solution(self):
        solver = PCG(sparse.csr_matrix([[3.0]]))
        result = block_pcg(solver, [[1]], x0=[[1 / 3]], rtol=1e-18, maxiter=5)
        self.assertFalse(result.converged)
        self.assertLess(result.steps, 5)
        assert_array_equal(result.residual, [2.0**-54])

    def test_reject_invalid_guess_even_for_zero_loads(self):
        solver = PCG(sparse.eye(2))
        for bad in (
            [1, 2],
            [[1]],
            [[1], [2]],
            [[1j, 2], [3, 0]],
            np.eye(2, dtype=bool),
            np.full((2, 2), np.nan),
            np.full((2, 2), np.inf),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "initial block"):
                block_pcg(solver, np.zeros((2, 2)), x0=bad)

    @unittest.skipUnless(find_spec("cupy"), "Optional CUDA")
    def test_device_correction_with_host_initial_block(self):
        import cupy

        if not cupy.is_available():
            self.skipTest("No CUDA device")
        a, x, x0 = separated_loads()
        for basis in (None, [1, 0, 0]):
            solver = PCG(a, coarse=basis, cuda=True)
            result = block_pcg(solver, a @ x, x0=x0, maxiter=12)
            self.assertTrue(result.converged)
            assert_allclose(result.x, x, atol=1e-10)
            assert_array_equal(result.x[:, -1], 0)
