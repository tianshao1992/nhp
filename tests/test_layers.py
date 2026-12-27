"""Independent full solves for the layered model and a row-wise heat balance."""

import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.fem import solve_layers
from research.sparse_solvers.layered import compare, coupled


class CoupledTests(unittest.TestCase):
    def setUp(self):
        self.a = sparse.csr_matrix([[4.0, -1.0], [-1.0, 3.0]])
        self.d = np.array([1.0, 0.3])
        self.b = np.arange(10.0).reshape(5, 2)

    def check(self, threads):
        for b in (self.b, self.b[:2], self.b[:1]):
            x = solve_layers(self.a, self.d, b, pardiso_threads=threads)
            # Directly sum the two neighbor fluxes, without using the spectrum.
            load = (self.a @ x.T).T.copy()
            flux = self.d * np.diff(x, axis=0)
            load[:-1] -= flux
            load[1:] += flux
            assert_allclose(load, b, atol=1e-12)
            assert_allclose(coupled(self.a, self.d, len(b)) @ x.ravel(), b.ravel(), atol=1e-12)

    def test_cosine_basis_and_end_conditions(self):
        self.check(None)

    @unittest.skipUnless(os.getenv("MKL_RT"), "Optional oneMKL")
    def test_single_symbolic_analysis(self):
        self.check(1)

    def test_independent_layers_do_not_mix_load_scales(self):
        b = np.array([[1.0], [1e17], [0.0], [1e-13]])
        out = solve_layers(sparse.eye(1), [0.0], b)
        assert_allclose(out, b, rtol=1e-15, atol=0.0)

    def test_one_factor_for_uncoupled_or_uniform_layers(self):
        loads = np.arange(70).reshape(2, 35).T
        uniform = np.broadcast_to(loads[0], loads.shape)
        for b, d in ((loads, np.zeros(2)), (uniform, self.d)):
            with patch("nhp.fem.layers.splu", wraps=splu) as factor:
                x = solve_layers(self.a, d, b)
            self.assertEqual(factor.call_count, 1)
            self.assertTrue(x.flags.writeable)
            assert_allclose(coupled(self.a, d, len(b)) @ x.ravel(), b.ravel(), atol=1e-12)
            if os.getenv("MKL_RT"):
                other = solve_layers(self.a, d, b, pardiso_threads=1)
                assert_allclose(other, x, rtol=1e-12, atol=1e-12)

    def test_invalid_model(self):
        for a, d, b in (
            (self.a, -self.d, self.b),
            (self.a, self.d, self.b.T),
            (self.a * 1j, self.d, self.b),
            (self.a, self.d, self.b * np.nan),
        ):
            with self.assertRaises(ValueError):
                solve_layers(a, d, b)

    @unittest.skipUnless(find_spec("pyamg"), "Optional PyAMG")
    def test_shared_cycle_validated_on_full_matrix(self):
        rows = list(
            compare(
                self.a,
                self.d,
                self.b,
                sparse.eye(2),
                methods=["DCT", "CPU-V"],
                repeat=1,
                rtol=1e-11,
                maxiter=20,
                threads=None,
            )
        )
        self.assertEqual([r["method"] for r in rows], ["DCT", "CPU-V", "CPU-V", "DCT"])
        for row in rows:
            self.assertTrue(row["passed"])
            self.assertLess(max(row["forward"], row["balance"], row["output"]), 1e-10)
