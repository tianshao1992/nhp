"""Optional oneMKL SPD and frequency-dependent solves, including runtime-free checks."""

import ctypes as ct
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import call, patch

import numpy as np
from scipy.linalg import eigvalsh
from scipy.sparse import csr_matrix, diags

from nhp.fem import FEMatrices, _pardiso, craig_bampton, pardiso64, pardiso_memory


def stiffness():
    return diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(7, 7), format="csr")


def phases(run):
    return [ct.cast(c.args[4], ct.POINTER(ct.c_int))[0] for c in run.call_args_list]


class PardisoChecks(unittest.TestCase):
    def test_failed_transpose_resets_phase_control(self):
        with patch.object(_pardiso, "_runtime") as load:
            driver = load.return_value.pardiso
            with _pardiso.sequence(stiffness().astype(complex)) as solve:
                ip = driver.call_args.args[11]
                driver.side_effect = RuntimeError("interrupted solve")
                with self.assertRaisesRegex(RuntimeError, "interrupted solve"):
                    solve(np.ones(7), trans="T")
                driver.side_effect = None
                self.assertEqual(ip[11], 0)

    def test_transpose_is_only_active_during_the_requested_solve(self):
        statuses = []

        def inspect(*args):
            phase = ct.cast(args[4], ct.POINTER(ct.c_int))[0]
            statuses.append((phase, args[11][11]))
            if phase == 33:
                ct.memset(args[14], 0, 7 * 16)

        k = stiffness().astype(complex)
        with patch.object(_pardiso, "_runtime") as load:
            load.return_value.pardiso.side_effect = inspect
            with _pardiso.sequence(k) as solve:
                for trans in ("T", "N", "H"):
                    solve(np.ones(7), trans=trans)
                with self.assertRaises(ValueError):
                    solve(np.ones(7), trans="X")
                solve.refactor(k)
                solve(np.ones(7))
        self.assertEqual(
            statuses, [(11, 0), (22, 0), (33, 2), (33, 0), (33, 1), (22, 0), (33, 0), (-1, 0)]
        )

    def test_symbolic_only_wide_counts_and_one_based_csr(self):
        k = stiffness()
        seen = []

        def analyze(*args):
            phase = ct.cast(args[4], ct.POINTER(ct.c_int64))[0]
            seen.append(phase)
            if phase == 11:
                p = ct.cast(args[7], ct.POINTER(ct.c_int64))
                self.assertEqual((p[0], p[7]), (1, 14))
                self.assertEqual(args[11][0], 0)
                args[11][14:18] = (100, 30, 110, 2**35)

        with patch.object(_pardiso, "_runtime") as load:
            lib = load.return_value
            lib.pardiso_64.side_effect = analyze
            lib.MKL_Set_Num_Threads_Local.return_value = 2
            estimate = pardiso_memory(k, 4)
            self.assertEqual(estimate.peak_kb, 140)
            self.assertEqual(estimate.factor_nnz, 2**35)
            self.assertEqual(seen, [11, -1])
            lib.pardisoinit.assert_not_called()
            lib.pardiso.assert_not_called()
            self.assertEqual(lib.MKL_Set_Num_Threads_Local.call_args_list, [call(4), call(2)] * 2)
            np.testing.assert_array_equal(k.indptr, stiffness().indptr)
            seen.clear()
            with self.assertRaises(MemoryError), pardiso64(k, max_peak_kb=139):
                pass
            self.assertEqual(seen, [11, -1])
            seen.clear()
            with pardiso64(k, max_peak_kb=140):
                self.assertEqual(seen, [11, 22])
            self.assertEqual(seen, [11, 22, -1])
            for limit in (0, 0.5, True, -1):
                with self.assertRaises(ValueError):
                    pardiso64(k, max_peak_kb=limit)

    def test_failed_symbolic_analysis_releases_without_factorization(self):
        with patch.object(_pardiso, "_runtime") as load:
            lib = load.return_value
            lib.MKL_Set_Num_Threads_Local.return_value = 1
            with self.assertRaisesRegex(ArithmeticError, "statistics"):
                pardiso_memory(stiffness(), 3)
            self.assertEqual(phases(lib.pardiso_64), [11, -1])
            self.assertEqual(lib.MKL_Set_Num_Threads_Local.call_args_list, [call(3), call(1)] * 2)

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
            for a in (k.astype(np.complex64), k.tocsc(), k.astype(np.float32)):
                with self.assertRaises(TypeError), _pardiso.sequence(a):
                    pass
            bad = k.astype(complex)
            bad.data[0] = complex(0, np.inf)
            with self.assertRaises(ValueError), _pardiso.sequence(bad):
                pass
            load.assert_not_called()

    def test_wrong_integer_abi_stops_before_passing_csr_pointers(self):
        # Restoring os.environ in place can delete unrelated empty values on Windows.
        with patch.object(os, "environ", {**os.environ, "MKL_INTERFACE_LAYER": "ILP64"}):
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
            self.assertEqual(phases(lib.pardiso), [12, -1])

    def test_pattern_dtype_and_owner_checked_before_native_update(self):
        k = stiffness()
        for bad, error in ((k @ k, ValueError), (k.astype(complex), TypeError)):
            with patch.object(_pardiso, "_runtime") as load:
                with _pardiso.sequence(k) as solve:
                    with ThreadPoolExecutor(1) as pool:
                        for fn, arg in ((solve, np.ones(7)), (solve.refactor, k)):
                            with self.assertRaisesRegex(RuntimeError, "owning thread"):
                                pool.submit(fn, arg).result()
                    with self.assertRaises(error):
                        solve.refactor(bad)
                    with self.assertRaisesRegex(RuntimeError, "refactor failed"):
                        solve(np.ones(7))
                self.assertEqual(phases(load.return_value.pardiso), [11, 22, -1])
                with self.assertRaisesRegex(RuntimeError, "released"):
                    solve.refactor(k)

    def test_analysis_and_update_failures_release_once_and_restore_threads(self):
        k = stiffness()
        for expected in ([11, -1], [11, 22, -1]):
            with patch.object(_pardiso, "_runtime") as load:
                lib = load.return_value
                lib.MKL_Set_Num_Threads_Local.return_value = 4
                lib.pardiso.side_effect = [None] * (len(expected) - 2) + [
                    RuntimeError("failed"),
                    None,
                ]
                with self.assertRaisesRegex(RuntimeError, "failed"), _pardiso.sequence(k, 1):
                    pass
                self.assertEqual(phases(lib.pardiso), expected)
                self.assertEqual(
                    lib.MKL_Set_Num_Threads_Local.call_args_list, [call(1), call(4)] * len(expected)
                )

    def test_complex_pivot_perturbation_prevents_silent_invalid_solution(self):
        k = stiffness().astype(complex)
        with patch.object(_pardiso, "_runtime") as load:
            lib = load.return_value
            with _pardiso.sequence(k) as solve:
                ip = lib.pardiso.call_args.args[11]
                ip[13] = 1  # mtype=13 may report success with perturbed pivots.
                with self.assertRaisesRegex(ArithmeticError, "perturbed"):
                    solve.refactor(k)
                with self.assertRaisesRegex(RuntimeError, "refactor failed"):
                    solve(np.ones(7))
            self.assertEqual(phases(lib.pardiso), [11, 22, 22, -1])


@unittest.skipUnless(os.getenv("MKL_RT"), "Set MKL_RT to test oneMKL PARDISO")
class PardisoNativeTests(unittest.TestCase):
    def test_general_transpose_conjugate_and_default_are_distinct(self):
        k = csr_matrix(np.array([[3 + 2j, 1 - 3j], [2 + 1j, 5 + 0.4j]]))
        b = np.array([[1j, 3.0], [1.0, 2.0 - 1j]])
        with _pardiso.sequence(k, 1) as solve:
            for i in range(2):
                a = (1 + i * 0.4j) * k
                if i:
                    solve.refactor(a)
                for trans, matrix in (("T", a.T), ("H", a.conj().T), ("N", a)):
                    np.testing.assert_allclose(
                        matrix @ solve(b, trans=trans), b, atol=1e-12, rtol=1e-12
                    )
                np.testing.assert_allclose(a @ solve(b[:, 0]), b[:, 0], atol=1e-12, rtol=1e-12)

    def test_native_symbolic_statistics(self):
        k = stiffness()
        estimate = pardiso_memory(k, 1)
        self.assertGreaterEqual(estimate.factor_nnz, k.shape[0])
        self.assertGreater(estimate.peak_kb, 0)
        self.assertGreaterEqual(estimate.peak_kb, estimate.analysis_kb)
        with pardiso64(k, max_peak_kb=1024**2, threads=1) as solve:
            b = np.arange(14.0).reshape(7, 2)
            for rhs in (b, b[:, 0]):
                np.testing.assert_allclose(k @ solve(rhs), rhs, atol=1e-13)
        with self.assertRaisesRegex(RuntimeError, "released"):
            solve(b)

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
        self.assertEqual(phases(run), [12, 33, 33, 33, 33, 33, -1])
        with self.assertRaisesRegex(RuntimeError, "released"):
            solve(b)

    def test_complex_dynamic_stiffness_same_pattern_different_values(self):
        k = stiffness()
        c = (k + diags(np.ones(6), 1)) * 0.02  # General, not complex symmetric.
        mass = diags(np.arange(1.0, 8.0))
        z = [(k - w**2 * mass + 1j * w * c).tocsr() for w in (0.3, 1.0, 4.0)]
        b = np.arange(21.0).reshape(7, 3)[:, ::2] * (1 + 2j)
        lib = _pardiso._runtime(Path(os.environ["MKL_RT"]))
        with patch.object(lib, "pardiso", wraps=lib.pardiso) as run:
            with _pardiso.sequence(z[0], threads=1) as solve:
                for i, matrix in enumerate(z):
                    if i:
                        solve.refactor(matrix)
                    for rhs in (b, b[:, 0].real):
                        x = solve(rhs)
                        self.assertEqual(x.dtype, np.complex128)
                        np.testing.assert_allclose(
                            x, np.linalg.solve(matrix.toarray(), rhs), atol=1e-11
                        )
            self.assertEqual(phases(run), [11] + [22, 33, 33] * 3 + [-1])
            ip = run.call_args_list[0].args[11]
            self.assertEqual((ip[10], ip[12]), (0, 0))

    def test_rescaled_damped_system_at_first_mode(self):
        k = stiffness()
        m = diags(np.arange(1.0, 8.0))
        omega = np.sqrt(eigvalsh(k.toarray(), m.toarray())[0])
        z = (1 + 1j * omega * 1e-6) * k - omega**2 * m
        b = np.arange(1.0, 22.0).reshape(7, 3) * (1 - 2j)
        ref = np.linalg.solve(z.toarray(), b)
        with _pardiso.sequence(z, threads=1) as solve:
            for scale in (1e-6, 1e6, 1.0):
                solve.refactor(scale * z)
                x = solve(scale * b)
                self.assertLess(np.linalg.norm(z @ x - b) / np.linalg.norm(b), 1e-8)
                self.assertLess(np.linalg.norm(x - ref) / np.linalg.norm(ref), 1e-8)

    def test_spd_update_and_nonpositive_pivot_invalidate_old_factor(self):
        k = stiffness()
        b = np.arange(14.0).reshape(7, 2)
        with _pardiso.sequence(k, threads=1) as solve:
            np.testing.assert_allclose(k @ solve(b), b, atol=1e-12)
            solve.refactor(1e-6 * k)
            np.testing.assert_allclose((1e-6 * k) @ solve(b), b, atol=1e-12)
            with self.assertRaisesRegex(ArithmeticError, "phase 22"):
                solve.refactor(k - 2.5 * diags(np.ones(7)))
            with self.assertRaisesRegex(RuntimeError, "refactor failed"):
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
