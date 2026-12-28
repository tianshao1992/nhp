"""Independent full solves for the layered model and a row-wise heat balance."""

import os
import unittest
from contextlib import contextmanager
from fractions import Fraction
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.fem import solve_layers
from research.sparse_solvers.layered import compare, coupled, inputs


class RailCouplingTests(unittest.TestCase):
    @staticmethod
    def section(t, mass, strength=1.0):
        a = sparse.csr_matrix([[1.0, t, -1], [t, 1.0, -1], [-1, -1, 2.0]])
        raw = a, np.arange(21.0).reshape(3, 7), sparse.eye(3), np.asarray(mass, dtype=float)
        with patch("research.sparse_solvers.layered.rail", return_value=raw):
            return inputs(3, 8, strength)

    def test_cancellation_does_not_disable_positive_coupling(self):
        # Leading minors 1, 1-t² and 2t(1-t) are positive. The exact sum 2t
        # can be lost if each row is rounded before adding the rows.
        t = 2.0**-54
        _, d, b, _ = self.section(t, [1, 1, 2], strength=2.0)
        assert_array_equal(d, [t, t, 2 * t])
        assert_array_equal(b[0], b[7])
        assert_array_equal(b[1], [1.0, 8.0, 15.0])

    def test_invalid_or_unrepresentable_section_coupling_is_rejected(self):
        for t in (0.0, -(2.0**-54), np.nan, np.inf):
            with self.subTest(t=t), self.assertRaises(ValueError):
                self.section(t, [1, 1, 1])
        for mass in ([1, 1], [1, 1, 0], [-1, 1, 1], [1, np.nan, 1], [1, 1, np.inf]):
            with self.subTest(mass=mass), self.assertRaises(ValueError):
                self.section(0.25, mass)
        for strength in (0.0, -1.0, np.inf, np.nan):
            with self.subTest(strength=strength), self.assertRaises(ValueError):
                self.section(0.25, [1, 1, 1], strength)
        with self.assertRaises(ArithmeticError):
            self.section(2.0**-54, [1, 1, 1], strength=1e-310)
        with self.assertRaises(ArithmeticError):
            self.section(0.9, [1, 1, 20], strength=1.7e308)

    def test_mass_units_cancel_even_if_the_intermediate_ratio_would_overflow(self):
        for unit in (1.0, 1e-310, 1e300):
            with self.subTest(unit=unit):
                _, d, _, _ = self.section(0.25, [unit] * 3)
                assert_allclose(d, np.full(3, 1 / 6), rtol=2e-16, atol=0)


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

    def test_odd_sources_do_not_drive_the_weak_constant_mode(self):
        # For the odd solution the middle DOF is exactly zero. The restricted
        # three-row problem is well conditioned even with very little heat loss.
        a = sparse.eye(1) * 2.0**-44
        b = np.array([0.1, 0.2, 0.3, 0.0, -0.3, -0.2, -0.1])[:, None]
        full = coupled(a, [1.0], len(b))
        left = np.linalg.solve(full[:3, :3].toarray(), b[:3])
        expected = np.vstack([left, [0.0], -left[::-1]])
        for threads in [None, 1] if os.getenv("MKL_RT") else [None]:
            x = solve_layers(a, [1.0], b, pardiso_threads=threads)
            assert_allclose(full @ x, b, atol=1e-14, rtol=0)
            assert_allclose(x, expected, atol=1e-14, rtol=0)

    @staticmethod
    def check_net_load(**options):
        # Sum the original equations along each column. Replace the last row
        # by that exact mean constraint for an independent, well-scaled solve.
        k = 2.0**-44
        b = np.array(
            [
                [0.1, 0.2, 0.3, -0.1, -0.2, -0.3, 0.0],
                [0.1, 0.2, 0.3, -0.1, -0.2, -0.3, 2.0**-57],
                [0.1, 0.2, -0.3, 0, -0.3, 0.2, 0.1],
                [1, 2, 3, 4, 5, 6, 7],
            ]
        ).T
        a = sparse.diags([k, k, k, 1.0])
        x = solve_layers(a, np.ones(4), b, **options)
        for j, loss in enumerate(a.diagonal()):
            full = coupled(sparse.eye(1) * loss, [1.0], len(b)).toarray()
            assert_allclose(full @ x[:, j], b[:, j], atol=2e-14, rtol=0)
            total = sum(map(Fraction, b[:, j]))
            full[-1] = 1.0
            rhs = b[:, j].copy()
            rhs[-1] = float(total / Fraction(loss))
            expected = np.linalg.solve(full, rhs)
            assert_allclose(x[:, j], expected, atol=2e-14, rtol=0)
        # Even reflection still retains a genuine, tiny constant load.
        mirror = solve_layers(sparse.eye(1) * k, [1.0], b[:, 2:3], **options)
        assert_allclose(mirror[:, 0], x[:, 2], atol=2e-14, rtol=0)

    def test_signed_loads_preserve_the_net_heat_without_clipping(self):
        self.check_net_load()
        if os.getenv("MKL_RT"):
            self.check_net_load(pardiso_threads=1)

    def test_signed_projection_across_panels_keeps_original_column_order(self):
        from math import fsum

        from nhp.fem.layers import _restore_constant_mode

        rng = np.random.default_rng(1024)
        b = rng.normal(size=(7, 3203))
        b[3] = 0
        b[4:] = -b[:3]
        b[:, ::5] = 1.0
        b[:, 2::5] = -1.0
        b[3, 3::5] += 1e-14
        dc = np.full(b.shape[1], -99.0)
        _restore_constant_mode(dc, b)
        expected = [
            fsum(col) / np.sqrt(len(b)) if min(col) < 0 < max(col) else -99.0 for col in b.T
        ]
        assert_array_equal(dc, expected)

    def test_signed_int64_net_load_precedes_conversion_to_float(self):
        # Conversion to float loses one unit in the middle layer. The exact
        # mean remains large enough to observe because the section is weak.
        b = np.array([2**60, -(2**60) + 1, 0], dtype=np.int64)
        k = 2.0**-62
        x = solve_layers(sparse.eye(1) * k, [1.0], b[:, None])
        assert_allclose(x.mean(), 1.0 / (3 * k), rtol=2e-15)

    def test_only_exact_reflections_remove_layer_factors(self):
        for n in (2, 5, 6, 7):
            top = np.arange(1, 1 + n // 2 * 2).reshape(-1, 2)
            for sign in (-1, 1):
                b = np.vstack([top, np.zeros((n % 2, 2), dtype=int), sign * top[::-1]])
                if sign == 1 and n == 2:
                    continue  # uniform, already covered
                perturbed = b.astype(float)
                perturbed[-1, 0] = np.nextafter(perturbed[-1, 0], np.inf)
                for loads, count in ((b, (n + (sign == 1)) // 2), (perturbed, n)):
                    with self.subTest(n=n, sign=sign, count=count):
                        original = loads.copy()
                        with patch("nhp.fem.layers.splu", wraps=splu) as fac:
                            x = solve_layers(self.a, self.d, loads)
                        self.assertEqual(fac.call_count, count)
                        assert_array_equal(loads, original)
                        full = coupled(self.a, self.d, n)
                        assert_allclose(full @ x.ravel(), loads.ravel(), atol=1e-13, rtol=0)

    def test_integer_negation_cannot_manufacture_odd_symmetry(self):
        for dtype, left, right in ((np.uint8, 3, 253), (np.int8, -128, -128)):
            b = np.array([[left, 1], [right, 255 if dtype == np.uint8 else -1]], dtype=dtype)
            x = solve_layers(self.a, self.d, b)
            assert_allclose(coupled(self.a, self.d, 2) @ x.ravel(), b.ravel(), atol=1e-12)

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

    def test_superlu_order_reaches_every_section_factorization(self):
        for order in (None, "COLAMD", "NATURAL", "MMD_AT_PLUS_A", "MMD_ATA"):
            for d, b, count in (
                (self.d, self.b, len(self.b)),
                (self.d, np.broadcast_to(self.b[1], self.b.shape), 1),
                (np.zeros_like(self.d), self.b, 1),
            ):
                with self.subTest(order=order, count=count):
                    with patch("nhp.fem.layers.splu", wraps=splu) as factor:
                        x = solve_layers(self.a, d, b, superlu_order=order)
                    self.assertEqual(factor.call_count, count)
                    for call in factor.call_args_list:
                        self.assertEqual(call.kwargs["permc_spec"], order or "MMD_AT_PLUS_A")
                    assert_allclose(coupled(self.a, d, len(b)) @ x.ravel(), b.ravel(), atol=1e-12)

    def test_superlu_order_cannot_be_silently_ignored(self):
        for option in ("", "colamd", False, 1, ["COLAMD"]):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "ordering"):
                solve_layers(self.a, self.d, self.b, superlu_order=option)
        for backend in (dict(cuda=True), dict(pardiso_threads=1)):
            with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, "superlu_order"):
                solve_layers(self.a, self.d, self.b, superlu_order="COLAMD", **backend)

    def _check_cuda(self, d, b):
        """Full sparse balance, including the insulated end rows."""
        original = b.copy()
        x = solve_layers(self.a, d, b, cuda=True)
        assert_array_equal(b, original)
        self.assertTrue(x.flags.writeable)
        self.assertEqual(x.shape, b.shape)
        full = coupled(self.a, d, len(b))
        assert_allclose(full @ x.ravel(), b.ravel(), rtol=1e-12, atol=1e-12)
        assert_allclose(x.ravel(), splu(full.tocsc()).solve(b.ravel().astype(float)), atol=1e-12)

    def test_cuda_sequence_with_host_standin(self):
        events = []

        @contextmanager
        def sequence(a, width):
            events.append(("open", width))
            matrix = a

            def update(other):
                nonlocal matrix
                self.assertEqual(other.dtype, np.float64)
                assert_array_equal(other.indices, a.indices)
                assert_array_equal(other.indptr, a.indptr)
                matrix = other
                events.append("update")

            def solve(rhs):
                self.assertIn(rhs.shape, ((2,), (2, 1), (2, width)))
                self.assertEqual(rhs.dtype, np.float64)
                events.append(rhs.shape)
                return np.linalg.solve(matrix.toarray(), rhs)

            solve.refactor = update
            yield solve
            events.append("close")

        with patch("nhp.fem._cudss.sequence", sequence):
            self._check_cuda(self.d, self.b)
            self.assertEqual(events, [("open", 1), (2,)] + ["update", (2,)] * 4 + ["close"])
            for sign, factors in ((-1, 2), (1, 3)):
                events.clear()
                b = np.vstack([self.b[:2], [0, 0], sign * self.b[1::-1]])
                self._check_cuda(self.d, b)
                path = [("open", 1), (2,)] + ["update", (2,)] * (factors - 1) + ["close"]
                self.assertEqual(events, path)
            events.clear()
            self._check_cuda(self.d, np.broadcast_to(self.b[0], (35, 2)))
            self.assertEqual(events, [("open", 1), (2,), "close"])

            for n, widths in ((8, [8]), (17, [16, 1]), (32, [16, 16]), (35, [16, 16, 16])):
                events.clear()
                self._check_cuda(np.zeros(2), np.arange(2 * n).reshape(2, n).T)
                expected = [("open", widths[0])] + [(2, m) for m in widths] + ["close"]
                self.assertEqual(events, expected)

    def test_cuda_options_and_failed_update(self):
        with patch("nhp.fem._cudss.sequence") as backend:
            solve_layers(self.a, self.d, self.b)
            for opts in (dict(cuda=True, pardiso_threads=1), dict(cuda="false")):
                with self.assertRaisesRegex(ValueError, "cuda"):
                    solve_layers(self.a, self.d, self.b, **opts)
            backend.assert_not_called()
            solve = backend.return_value.__enter__.return_value
            solve.side_effect = lambda b: b
            solve.refactor.side_effect = ArithmeticError("factorization failed")
            with self.assertRaisesRegex(ArithmeticError, "factorization failed"):
                solve_layers(self.a, self.d, self.b, cuda=True)
            backend.return_value.__exit__.assert_called_once()
            self.assertEqual(solve.call_count, 1)

    @unittest.skipUnless(find_spec("cupy") and find_spec("nvmath"), "optional CUDA solver")
    def test_cuda_layer_factors_and_full_balance(self):
        if os.getenv("CUDA_VISIBLE_DEVICES") in ("", "-1"):
            self.skipTest("a CUDA device is required")
        import cupy as cp
        from nvmath.bindings import cudss

        if not cp.is_available():
            self.skipTest("a CUDA device is required")
        self.check_net_load(cuda=True)
        for d, b, factors, solves in (
            (self.d, self.b, 5, 5),
            (self.d, np.vstack([self.b[:2], [0, 0], -self.b[1::-1]]), 2, 2),
            (self.d, np.vstack([self.b[:2], [0, 0], self.b[1::-1]]), 3, 3),
            (self.d, np.broadcast_to(self.b[0], (35, 2)), 1, 1),
            (np.zeros(2), np.arange(70).reshape(2, 35).T, 1, 3),
            (np.zeros(2), np.arange(34).reshape(17, 2), 1, 2),
        ):
            with patch.object(cudss, "execute", wraps=cudss.execute) as execute:
                self._check_cuda(d, b)
            phases = [call.args[1] for call in execute.call_args_list]
            self.assertEqual(phases.count(cudss.Phase.ANALYSIS), 1)
            self.assertEqual(phases.count(cudss.Phase.FACTORIZATION), factors)
            self.assertEqual(phases.count(cudss.Phase.SOLVE), solves)

    def test_invalid_model(self):
        for a, d, b in (
            (self.a, -self.d, self.b),
            (self.a, self.d, self.b.T),
            (self.a * 1j, self.d, self.b),
            (self.a, self.d, self.b * np.nan),
        ):
            with self.assertRaises(ValueError):
                solve_layers(a, d, b)

    def test_balanced_sources_and_distinct_direct_methods(self):
        def rows(b, methods):
            return list(
                compare(
                    self.a,
                    self.d,
                    b,
                    sparse.eye(2),
                    methods=methods,
                    repeat=1,
                    rtol=1e-10,
                    maxiter=20,
                    threads=1,
                )
            )

        def direct(a, d, b, **kwargs):
            return solve_layers(a, d, b)

        with patch("research.sparse_solvers.layered.solve_layers", side_effect=direct) as calls:
            with np.errstate(divide="raise", invalid="raise"):
                out = rows(self.b - self.b.mean(), ["DCT", "DCT-cuDSS"])
            cpu, gpu = dict(pardiso_threads=1), dict(cuda=True)
            self.assertEqual([c.kwargs for c in calls.call_args_list], [cpu, gpu, gpu, cpu])
            self.assertTrue(all(r["passed"] and r["balance"] < 1e-12 for r in out))
        with self.assertRaisesRegex(ValueError, "heat"):
            rows(self.b * 0, ["DCT"])
        with self.assertRaisesRegex(ValueError, "known"):
            rows(self.b, ["DCT", "invalid"])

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
