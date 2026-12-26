"""Optional oneMKL SPD factorization, including validation without a runtime."""

import ctypes as ct
import os
import unittest
from pathlib import Path
from unittest.mock import call, patch

import numpy as np
from scipy.sparse import csr_matrix, diags

from nhp.fem import FEMatrices, _pardiso, craig_bampton


def stiffness():
    return diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(7, 7), format="csr")


class PardisoChecks(unittest.TestCase):
    def test_invalid_inputs_before_loading_library(self):
        k = stiffness()
        fe = FEMatrices(K=k, M=np.eye(7))
        with self.assertRaisesRegex(ValueError, "either"):
            craig_bampton(fe, [1], 1, cuda=True, pardiso_threads=1)
        with patch.object(_pardiso, "_runtime") as load:
            for count in (False, 0, -1, 1.5, 2**31):
                with self.assertRaisesRegex(ValueError, "threads"):
                    craig_bampton(fe, [1], 1, pardiso_threads=count)
            for a in (k.tocsc(), k.astype(complex), k.astype(np.float32), np.eye(7)):
                with self.assertRaises(TypeError), _pardiso.factor(a):
                    pass
            for a in (k[:, :4], k * np.nan, -k, k + diags([1.0] * 6, 1)):
                with self.assertRaises(ValueError), _pardiso.factor(a):
                    pass
            load.assert_not_called()

    def test_wrong_integer_abi_stops_before_passing_csr_pointers(self):
        with patch.dict(os.environ, MKL_INTERFACE_LAYER="ILP64"):
            with self.assertRaisesRegex(ValueError, "LP64"), _pardiso.factor(stiffness()):
                pass
        with patch.object(_pardiso, "_runtime") as load:
            # An earlier caller could have initialized ILP64 even with no environment setting.
            def initialize(pt, kind, ip):
                ct.memset(ip, 0, 64 * 8)

            load.return_value.pardisoinit.side_effect = initialize
            with self.assertRaisesRegex(RuntimeError, "LP64"), _pardiso.factor(stiffness()):
                pass
            load.return_value.pardiso.assert_not_called()

    def test_threads_and_factor_restored_on_failure(self):
        with patch.object(_pardiso, "_runtime") as load:
            lib = load.return_value
            lib.MKL_Set_Num_Threads_Local.return_value = 0
            lib.pardiso.side_effect = [RuntimeError("factor failed"), None]
            with (
                self.assertRaisesRegex(RuntimeError, "factor failed"),
                _pardiso.factor(stiffness(), 1),
            ):
                pass
            self.assertEqual(lib.MKL_Set_Num_Threads_Local.call_args_list, [call(1), call(0)] * 2)
            release = lib.pardiso.call_args_list[-1].args[4]
            self.assertEqual(ct.cast(release, ct.POINTER(ct.c_int))[0], -1)


@unittest.skipUnless(os.getenv("MKL_RT"), "Set MKL_RT to test oneMKL PARDISO")
class PardisoNativeTests(unittest.TestCase):
    def test_block_vector_and_lifetime(self):
        k = stiffness()
        k.indptr, k.indices = k.indptr.astype(np.int64), k.indices.astype(np.int64)
        b = np.arange(21.0).reshape(7, 3)
        lib = _pardiso._runtime(Path(os.environ["MKL_RT"]))
        with patch.object(lib, "pardiso", wraps=lib.pardiso) as run:
            with _pardiso.factor(k, threads=1) as solve:
                first = solve(b)
                for rhs in (b[:, 1], b[:, :1], b[:, ::2], 2 * b):
                    x = solve(rhs)
                    self.assertEqual(x.shape, rhs.shape)
                    np.testing.assert_allclose(k @ x, rhs, atol=1e-13)
                np.testing.assert_allclose(k @ first, b, atol=1e-13)
                for bad in (b[1:], b[:, :0], b[..., None], 1j * b, np.nan * b):
                    with self.assertRaises(ValueError):
                        solve(bad)
        phases = [ct.cast(c.args[4], ct.POINTER(ct.c_int))[0] for c in run.call_args_list]
        self.assertEqual(phases, [12, 33, 33, 33, 33, 33, -1])
        with self.assertRaisesRegex(RuntimeError, "released"):
            solve(b)

    def test_nonpositive_pivot(self):
        for off in (1.0, 2.0):
            k = csr_matrix([[1.0, off], [off, 1.0]])
            with self.assertRaisesRegex(ArithmeticError, "phase 12"), _pardiso.factor(k, 1):
                pass

    def test_enriched_modes_and_physical_ports_match_superlu(self):
        fe = FEMatrices(K=stiffness(), M=diags(np.arange(1.0, 8.0)))
        v, hz, _ = craig_bampton(fe, [5, 1], 2, enrich=True)
        w, actual, _ = craig_bampton(fe, [5, 1], 2, enrich=True, pardiso_threads=1)
        np.testing.assert_allclose(actual, hz, rtol=1e-10)
        z = fe.K - 0.05 * fe.M

        def ports(basis):
            return np.linalg.inv(basis.T @ (z @ basis))[:2, :2]

        np.testing.assert_allclose(ports(w), ports(v), atol=1e-12)
