"""Check box solves against a physical stencil, independently of the sine basis."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.fft import dstn

from nhp.fem import separable
from nhp.fem.separable import box_solve
from research.sparse_solvers.systems import grid


def stencil(x, shift):
    b = shift * x
    for axis in range(3):
        pad = [(0, 0)] * 3
        pad[axis] = (1, 1)
        b -= np.diff(np.pad(x, pad), n=2, axis=axis)
    return b


class BoxTests(unittest.TestCase):
    def test_poisson_and_shifted_grid(self):
        for kind, shift in (("poisson", 0.0), ("shift", 1.0)):
            model = grid(7, 3, kind=kind)
            x = box_solve(model.b.reshape(7, 7, 7), shift=shift)
            assert_allclose(model.a @ x.reshape(-1, 1), model.b, atol=1e-13, rtol=0)

    def test_rectangular_stencil_and_host_input(self):
        for shape in ((1, 1, 1), (1, 5, 8), (4, 3, 7)):
            b = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)[:, :, ::-1] + 1
            before = b.copy()
            with patch.object(separable, "_BATCH", 35):
                x = box_solve(b, shift=0.25)
            self.assertEqual(x.dtype, np.float64)
            assert_allclose(stencil(x, 0.25), b, atol=1e-12, rtol=0)
            assert_array_equal(b, before)

    def test_odd_extension_cpu_cross_check(self):
        # Validate the GPU algorithm on NumPy, including a short final batch.
        b = np.random.default_rng(42).normal(size=(7, 4, 5))
        y = b.copy()
        with patch.object(separable, "_BATCH", 108):
            separable._odd_dst(y, np)
            assert_allclose(y, dstn(b, type=1, norm="ortho"), atol=1e-14, rtol=0)
            separable._odd_dst(y, np)
            assert_allclose(y, b, atol=1e-14, rtol=0)

    def test_invalid_grid_and_nonpositive_operator(self):
        b = np.ones((3, 4, 5))
        for bad in (b[0], b[:0], b * np.nan, 1j * b):
            with self.assertRaises(ValueError):
                box_solve(bad)
        for shift in (np.nan, np.inf, 1j, -6.0):
            with self.assertRaises(ValueError):
                box_solve(b, shift=shift)


@unittest.skipUnless(find_spec("cupy"), "Optional CUDA")
class BoxCudaTests(unittest.TestCase):
    def test_cuda_returns_host_solution(self):
        import cupy

        if not cupy.is_available():
            self.skipTest("No CUDA device")
        b = np.random.default_rng(42).normal(size=(7, 4, 5))
        for shift in (0.0, 1.0):
            with patch.object(separable, "_BATCH", 108):
                x = box_solve(b, shift=shift, cuda=True)
            self.assertIsInstance(x, np.ndarray)
            self.assertEqual(x.dtype, np.float64)
            assert_allclose(stencil(x, shift), b, atol=1e-12, rtol=0)
