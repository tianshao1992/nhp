"""Schur action, local factor reuse and independent full equation checks."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.fem import SchurPCG, layer_partition
from nhp.fem.schur import _costs, _factor, _select_cache
from research.sparse_solvers.reservoir import node_graph
from research.sparse_solvers.reservoir_schur import study
from research.sparse_solvers.schur import (
    METHODS,
    beam,
    cache_cases,
    measure,
    mixed_loads,
    partition,
)
from research.sparse_solvers.systems import System


def chain(n=8):
    return sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")


class SchurTests(unittest.TestCase):
    def test_packed_pilot_validates_integer_loads_and_skips_single_panel(self):
        a = chain(17)
        labels = layer_partition(a, 4)
        b = np.arange(85).reshape(17, 5)
        x = np.linalg.solve(a.toarray(), b)

        def run(n, width):
            system = System("chain", a, b[:, :n], x[:, :n])
            return measure(
                system,
                labels,
                None,
                4,
                "Schur",
                1,
                1e-9,
                100,
                cache_kib=16,
                pilot=True,
                batch_size=width,
                pack=True,
            )

        self.assertTrue(run(5, 2)["passed"])
        with patch.object(SchurPCG, "_packed", side_effect=AssertionError("No second panel")):
            self.assertTrue(run(1, 1)["passed"])
            self.assertTrue(run(5, 5)["passed"])

    def test_active_pilot_discards_interior_only_loads_but_keeps_all_solutions(self):
        a = chain(41)
        labels = layer_partition(a, 6)
        ref = np.random.default_rng(97).normal(size=(41, 12))
        source = System("chain", a, a @ ref, ref.copy())

        def run(idle, layout, width, cap=100, pack=True):
            model = mixed_loads(source, labels, idle, layout)
            return measure(
                model,
                labels,
                None,
                6,
                "Schur",
                1,
                1e-9,
                cap,
                cache_kib=8,
                pilot=True,
                batch_size=width,
                pack=pack,
            )

        with patch("nhp.fem.schur._costs", return_value=(4, 1, 1)):
            first = run(1, "first", 1, pack=False)
            self.assertEqual(first["forecast_actions"], 0)
            for layout in ("first", "last", "spread"):
                row = run(4, layout, 3)
                self.assertEqual(row["policy"], "active")
                self.assertEqual(row["iterating_columns"], 8)
                self.assertEqual(row["forecast_width"], 3)
                self.assertEqual(row["forecast_actions"], int(row["pilot_steps"] * 5 / 3))
                self.assertGreater(row["cached_bytes"], 0)
                self.assertTrue(row["passed"])
                self.assertLess(row["forward"], 1e-8)
                self.assertLessEqual(row["iteration_panels"], 15)
            self.assertEqual(run(7, "last", 3)["forecast_width"], 2)
        with patch.object(SchurPCG, "with_cache", side_effect=AssertionError("No useful pilot")):
            for idle in (9, 11, 12):
                row = run(idle, "first", 3)
                self.assertTrue(row["passed"])
                self.assertEqual(row["forecast_actions"], 0)
                self.assertEqual(row["iterating_columns"], 12 - idle)
            self.assertFalse(run(0, "last", 2, cap=1)["passed"])
        assert_array_equal(source.reference, ref)
        self.assertEqual(len(cache_cases(["Schur"], [0, 8], True, [3], pack=True)), 3)
        for idle, layout in ((-1, "last"), (13, "first"), (0, "other")):
            with self.assertRaises(ValueError):
                mixed_loads(source, labels, idle, layout)

    def test_pack_by_condensed_load_after_coarse_projection(self):
        a = chain(19)
        labels = np.array([0] * 7 + [-1] * 5 + [1] * 7)
        g = labels < 0
        rng = np.random.default_rng(91)
        exact = rng.normal(size=(19, 15))
        exact[np.ix_(g, np.arange(0, 15, 3))] = 0
        exact[np.ix_(g, np.arange(1, 15, 3))] = 1
        exact[:, 1] = 0
        exact[:, 2] *= 1e-9
        b = a @ exact
        original = b.copy()
        for basis in (np.ones((5, 1)), sparse.csr_matrix(np.ones((5, 1)))):
            solver = SchurPCG(a, labels, coarse=basis)
            with (
                patch.object(solver, "_iterate", wraps=solver._iterate) as iterate,
                patch.object(solver, "_condense", wraps=solver._condense) as condense,
            ):
                out = solver.solve(b, batch_size=4, pack=True, rtol=1e-10)
            self.assertEqual(iterate.call_count, 2)
            self.assertEqual(sum(c.args[0].shape[1] for c in condense.call_args_list), 14)
            self.assertTrue(out.converged)
            assert_array_equal(out.steps > 0, np.arange(15) % 3 == 2)
            assert_allclose(out.x, exact, atol=1e-13, rtol=1e-10)
            assert_array_equal(b, original)
            for size in (1, 3, 20):
                perm = rng.permutation(15)
                other = solver.solve(b[:, perm], batch_size=size, pack=True)
                self.assertTrue(other.converged)
                assert_allclose(other.x, exact[:, perm], atol=1e-13, rtol=1e-10)
        with self.assertRaises(ValueError):
            solver.solve(b, pack=1)

    def test_empty_and_capped_packed_panels_never_select_cache(self):
        a = chain(21)
        solver = SchurPCG(a, layer_partition(a, 5))
        b = np.random.default_rng(13).normal(size=(21, 7))

        def reject(*_):
            raise AssertionError("Useless calibration")

        z = solver._packed(b * 0, 1e-10, 1, 3, reject)
        self.assertTrue(z.converged)
        assert_array_equal(z.x, 0)
        out = solver._packed(b, 1e-10, 1, 3, reject)
        self.assertFalse(out.converged)
        assert_array_equal(out.steps, 1)
        self.assertTrue(solver._packed(b, 1e-10, 50, 7, reject).converged)

    def test_measure_cache_action_at_requested_width(self):
        a = chain(21)
        base = SchurPCG(a, layer_partition(a, 4))
        with patch("nhp.fem.schur._costs", return_value=(4, 1, 8)) as costs:
            tuned = base.with_cache(1024, actions=8, batch_size=3)
        self.assertTrue(tuned.cached_bytes > 0)
        self.assertTrue(all(c.args[1] == 3 for c in costs.call_args_list))
        for bad in (True, 0, -1, 0.5):
            with self.assertRaises(ValueError):
                base.with_cache(1024, actions=8, batch_size=bad)
        for part in base.domains:
            self.assertTrue(all(t >= 0 for t in _costs(part, 3)))

    def test_recover_and_check_nonzero_columns_together_even_without_interface_work(self):
        a = chain(16)
        solver = SchurPCG(a, layer_partition(a, 3))
        exact = np.random.default_rng(89).normal(size=(16, 8))
        exact[solver.interface] = 0
        exact[:, 2] = 0
        b = a @ exact
        with (
            patch.object(solver, "_recover", wraps=solver._recover) as recover,
            patch.object(solver, "_check", wraps=solver._check) as check,
            patch.object(solver, "_column", side_effect=AssertionError("Unnecessary restart")),
        ):
            out = solver.solve(b, batch_size=4)
        self.assertTrue(out.converged)
        assert_array_equal(out.steps, 0)
        assert_allclose(out.x, exact, atol=1e-13)
        for action in (recover, check):
            self.assertEqual([c.args[0].shape[1] for c in action.call_args_list], [3, 4])

    def test_retry_only_the_failed_column_after_bulk_recovery(self):
        a = sparse.csr_matrix([[1.0, 1e-13, 0], [0, 1, 0], [0, 0, 2]])
        solver = SchurPCG(a, [0, -1, 1])
        b = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        with patch.object(solver, "_recover", wraps=solver._recover) as recover:
            out = solver.solve(b, rtol=1e-14, batch_size=2)
        self.assertTrue(out.converged)
        self.assertEqual([c.args[0].shape for c in recover.call_args_list], [(3, 2), (3,)])
        assert_array_equal(out.restarts, [1, 0])
        with patch.object(solver, "_column", side_effect=AssertionError("No iterations left")):
            limited = solver.solve(b, rtol=1e-14, batch_size=2, maxiter=1)
        self.assertFalse(limited.converged)
        assert_array_equal(limited.restarts, 0)
        assert_array_equal(limited.steps, [1, 0])

    def test_independent_panel_repeated_zero_and_scaled_rhs(self):
        a = chain(45)
        labels = layer_partition(a, 6)
        b = np.random.default_rng(23).normal(size=(45, 14))[:, ::2]
        b[:, 1] = 0
        b[:, 2] = b[:, 0]
        b[:, 3] *= 1e-14
        original = b.copy()
        expected = np.linalg.solve(a.toarray(), b)
        for method in ("jacobi", "principal"):
            for budget in (0, 8, 1024):
                for z in (None, np.ones((5, 1)), sparse.eye(5, 2, format="csr")):
                    solver = SchurPCG(
                        a, labels, preconditioner=method, cache_bytes=budget, coarse=z
                    )
                    out = solver.solve(b, rtol=1e-10, batch_size=3)
                    self.assertTrue(out.converged)
                    self.assertEqual(out.steps[1], 0)
                    self.assertEqual(out.steps[0], out.steps[2])
                    assert_allclose(out.x, expected, rtol=1e-9, atol=0)
                    assert_array_equal(b, original)
        zeros = solver.solve(np.zeros_like(b), batch_size=100)
        self.assertTrue(zeros.converged)
        assert_array_equal(zeros.steps, 0)
        for bad in (True, 0, -1, 0.5):
            with self.assertRaisesRegex(ValueError, "batch_size"):
                solver.solve(b, batch_size=bad)

    def test_large_norm_cannot_hide_failed_raw_residual(self):
        a = sparse.csr_matrix([[1e40, 1, 0], [1, 1, 0], [0, 0, 1e40]])
        solver = SchurPCG(a, [-1, -1, 0])
        b = np.array([0.0, 1e153, 1e160])
        panel = np.column_stack([b, 0 * b])
        # One Jacobi step leaves a 1e153 defect on the first interface row.
        for load, width, pack in ((b, 1, False), (panel, 2, False), (panel, 1, True)):
            out = solver.solve(load, maxiter=1, rtol=1e-8, batch_size=width, pack=pack)
            self.assertFalse(out.converged)
            self.assertEqual(out.steps[0], 1)
            assert_allclose(out.residual[0], 1e-7, rtol=1e-12, atol=0)
            assert_allclose(out.scaled_residual[0], 1e-20, rtol=1e-12, atol=0)

    def test_mixed_exponents_preserve_panel_order_and_idle_columns(self):
        a = chain(15)
        labels = layer_partition(a, 4)
        x = np.random.default_rng(84).normal(size=(15, 7))
        x[labels == -1, 1] = 0
        x[:, 4] = x[:, 0]
        scales = np.array([1e-175, 1e160, 1.0, 0.0, 1e-175, -1e250, 1e-280])
        loads = (a @ x) * scales
        original = loads.copy()
        active = scales != 0
        for method in ("jacobi", "principal"):
            solver = SchurPCG(a, labels, preconditioner=method, cache_bytes=1024)
            for width, pack in ((1, False), (3, False), (2, True), (10, False)):
                out = solver.solve(loads, batch_size=width, pack=pack, rtol=1e-10)
                self.assertTrue(out.converged)
                self.assertEqual(out.steps[0], out.steps[4])
                assert_array_equal(out.steps[[1, 3]], 0)
                assert_array_equal(out.x[:, 3], 0)
                recovered = out.x[:, active] / scales[active]
                assert_allclose(recovered, x[:, active], atol=1e-12, rtol=1e-11)
                assert_allclose(a @ recovered, loads[:, active] / scales[active], atol=1e-12)
        assert_array_equal(loads, original)

    def test_extreme_output_and_lost_input_component(self):
        tiny = np.nextafter(0.0, 1.0)
        solver = SchurPCG(4 * sparse.eye(2), [-1, 0])
        # Successful normalized solve, but the returned displacement rounds to zero.
        with np.errstate(all="raise"):
            out = solver.solve([tiny, 0.0])
        self.assertFalse(out.converged)
        assert_array_equal(out.x, 0)
        assert_array_equal(out.residual, 1.0)
        with self.assertRaisesRegex(ArithmeticError, "component"):
            solver.solve([1e175, 1e-175])
        with self.assertRaisesRegex(ArithmeticError, "finite range"):
            SchurPCG(0.25 * sparse.eye(2), [-1, 0]).solve([1e308, 0.0])

    def test_panel_shrinks_and_keeps_per_column_budget(self):
        a = sparse.block_diag([chain(5), chain(1)], format="csr")
        solver = SchurPCG(a, [-1] * 5 + [0])
        b = np.eye(6)[:, [0, 2, 5]]
        with patch.object(solver, "_action", wraps=solver._action) as apply:
            out = solver.solve(b, batch_size=3)
        self.assertTrue(out.converged)
        assert_array_equal(out.steps, [5, 3, 0])
        self.assertEqual([c.args[0].shape[1] for c in apply.call_args_list], [2, 2, 2, 1, 1])
        short = solver.solve(b, batch_size=3, maxiter=3)
        self.assertFalse(short.converged)
        assert_array_equal(short.steps, [3, 3, 0])
        self.assertGreater(short.residual[0], 1e-3)
        self.assertLess(short.residual[1:].max(), 1e-12)

    def test_panel_can_restart_on_original_and_reject_negative_curvature(self):
        a = sparse.csr_matrix([[1.0, 1e-13, 0], [0, 1, 0], [0, 0, 2]])
        b = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        out = SchurPCG(a, [0, -1, 1]).solve(b, rtol=1e-14, batch_size=2)
        self.assertTrue(out.converged)
        self.assertGreater(out.restarts[0], 0)
        self.assertEqual(out.restarts[1], 0)
        assert_allclose(a @ out.x, b, atol=1e-14, rtol=0)
        bad = sparse.csr_matrix([[1.0, 2, 0], [2, 1, 0], [0, 0, 2]])
        with self.assertRaisesRegex(ArithmeticError, "curvature"):
            SchurPCG(bad, [0, -1, 1]).solve(b, batch_size=2)

    def test_profiled_storage_ranking_and_skips(self):
        parts = [SimpleNamespace(trace=range(n)) for n in (0, 1, 3, 2, 12)]
        # With 8 bytes already used the 72-byte block no longer fits.
        # Still consider the 32-byte block, or prefer the large block alone.
        with patch("nhp.fem.schur._costs") as cost:
            for budget, count in ((0, 10), (7, 10), (100, 0)):
                self.assertEqual(_select_cache(parts, budget, count), [])
            self.assertEqual(_select_cache(parts[-1:], 2000, 0), [])
            cost.assert_not_called()
            for gains, expected in (
                ((8, 10, 3), [1, 3]),
                ((3, 10, 3), [2]),
                ((-1, 0, -1), []),
            ):
                cost.side_effect = [(2 + g / 8, 1, 8) for g in gains]
                self.assertEqual(_select_cache(parts, 72, 10), expected)
            self.assertEqual(cost.call_count, 9)

    def test_cache_after_pilot_reuses_factors_and_preserves_original(self):
        a = chain(20)
        labels = [0] * 5 + [-1] + [1] * 6 + [-1] + [2] * 7
        rhs = np.random.default_rng(72).normal(size=(20, 4))
        reference = np.linalg.solve(a.toarray(), rhs)
        for coarse in (None, np.ones((2, 1)), sparse.eye(2, 1, format="csr")):
            base = SchurPCG(a, labels, preconditioner="principal", coarse=coarse)
            self.assertTrue(base.solve(rhs[:, 0]).converged)
            self.assertTrue(all(t >= 0 for t in _costs(base.domains[1])))
            with (
                patch("nhp.fem.schur._factor", side_effect=AssertionError("Repeated factor")),
                patch("nhp.fem.schur._costs", return_value=(4, 1, 8)),
            ):
                tuned = base.with_cache(16, actions=100)
            self.assertEqual(base.cached_bytes, 0)
            self.assertEqual(tuned.cached_bytes, 16)
            for left, right in zip(tuned.domains, base.domains, strict=True):
                self.assertIs(left.factor, right.factor)
            self.assertIs(tuned._t, base._t)
            assert_allclose(tuned.operator @ np.eye(2), base.operator @ np.eye(2), atol=1e-14)
            out = tuned.solve(rhs[:, 1:])
            self.assertTrue(out.converged)
            assert_allclose(out.x, reference[:, 1:], atol=1e-12)
            with self.assertRaisesRegex(ValueError, "uncached"):
                tuned.with_cache(32, actions=1)
        for bad in (True, 0.5, -1, None):
            with self.assertRaisesRegex(ValueError, "actions"):
                base.with_cache(128, actions=bad)
            with self.assertRaisesRegex(ValueError, "cache_bytes"):
                base.with_cache(bad, actions=100)

    def test_cache_budget_selects_whole_local_traces(self):
        # The largest trace comes first. One disconnected interior has no trace.
        a = sparse.block_diag([chain(8), chain(1)], format="csr")
        labels = [9, 9, -1, 1, 1, -1, 8, 8, 20]
        rhs = np.arange(27.0).reshape(9, 3)
        rhs[:, 1] = 0
        expected = np.linalg.solve(a.toarray(), rhs)
        base = SchurPCG(a, labels)
        eye = np.eye(len(base.interface))
        for limit, size in ((0, 0), (7, 0), (8, 8), (47, 16), (48, 48), (1024, 48)):
            solver = SchurPCG(a, labels, cache_bytes=limit)
            self.assertEqual(solver.cached_bytes, size)
            self.assertEqual(solver.factor_nnz, base.factor_nnz)
            self.assertIsNone(solver.domains[-1].condensed)
            self.assertEqual(solver.domains[0].condensed is not None, size == 48)
            assert_allclose(solver.operator @ eye, base.operator @ eye, atol=1e-14)
            out = solver.solve(rhs, rtol=1e-11)
            self.assertTrue(out.converged)
            assert_allclose(out.x, expected, atol=1e-12)
        for bad in (-1, True, 1.2, None):
            with self.assertRaisesRegex(ValueError, "cache_bytes"):
                SchurPCG(a, labels, cache_bytes=bad)

    def test_cached_batches_match_dense_schur_and_sparse_coarse(self):
        # 53 trace columns span three batches. The correction itself has rank <= 17.
        rng = np.random.default_rng(42)
        b = rng.normal(size=(17, 53)) / 20
        k = np.eye(17) + chain(17).toarray()
        a = sparse.csr_matrix(np.block([[k, b], [b.T, np.eye(53)]]))
        labels = [0] * 17 + [-1] * 53
        z = sparse.eye(53, 30, format="csr")
        s = np.eye(53) - b.T @ np.linalg.solve(k, b)
        rhs = rng.normal(size=(70, 3))
        for basis in (z, z.toarray()):
            solver = SchurPCG(a, labels, cache_bytes=8 * 53**2, coarse=basis)
            c = solver.domains[0].condensed
            assert_array_equal(c, c.T)
            assert_allclose(c, np.eye(53) - s, atol=1e-14)
            values = solver._st.toarray() if sparse.issparse(basis) else solver._st
            assert_allclose(values, s @ solver._t, atol=1e-13)
            before = rhs.copy()
            assert_allclose(solver.operator @ rhs[17:], s @ rhs[17:], atol=1e-13)
            assert_allclose(solver.operator @ rhs[17:, 0], s @ rhs[17:, 0], atol=1e-13)
            out = solver.solve(rhs, rtol=1e-11)
            self.assertTrue(out.converged)
            assert_array_equal(rhs, before)
            assert_allclose(out.x, np.linalg.solve(a.toarray(), rhs), atol=1e-10)

        widths = []

        def tracked(matrix):
            lu = _factor(matrix)

            def solve(x):
                widths.append(x.shape[1])
                return lu.solve(x)

            return SimpleNamespace(solve=solve, nnz=lu.nnz)

        with patch("nhp.fem.schur._factor", side_effect=tracked):
            solver = SchurPCG(a, labels, cache_bytes=8 * 53**2)
            assert_allclose(solver.operator @ rhs[17:], s @ rhs[17:], atol=1e-13)
            self.assertEqual(widths, [24, 24, 5])

    def test_cache_benchmark_keeps_controls_unique(self):
        cases = cache_cases(["Nodal", "Schur"], [0, 1], True, [1, 4])
        self.assertEqual(len(cases), 6)
        self.assertEqual([r for r in cases if r[2]], [("Schur", 1, True, 1)])
        for bad in ([], [0], [1, 1], [4]):
            with self.assertRaises(ValueError):
                cache_cases(["Schur"], [1], True, bad)
        for invalid in ([], [-1], [1, 1]):
            with self.assertRaises(ValueError):
                cache_cases(["Schur"], invalid)
        a = sparse.kron(chain(31), np.eye(3), format="csr")
        rows = list(
            study(
                a,
                15,
                6,
                parts=[3],
                loads=2,
                methods=["Nodal", "Schur"],
                max_nodes=20,
                repeat=1,
                rtol=1e-10,
                maxiter=100,
                cache_kib=[0, 1],
                probe=True,
            )
        )
        self.assertEqual(len(rows), 10)
        self.assertTrue(all(r["passed"] for r in rows))
        for r in rows:
            if r["cache_kib"] and r["origin"] == "seed":
                # From the middle of a chain each cut has two sides, doubling the trace.
                self.assertEqual(r["cached_domains"], 2)
                self.assertEqual((r["cached_columns"], r["trace_columns"]), (12, 24))
                self.assertEqual(r["cached_bytes"], 8 * (6**2 + 6**2))
            elif r["cache_kib"]:
                self.assertEqual(r["cached_domains"], 3)
                self.assertEqual(r["cached_columns"], r["trace_columns"])
                self.assertEqual(r["cached_bytes"], 8 * (3**2 + 6**2 + 3**2))
                self.assertGreater(r["action_us"], 0)
            else:
                self.assertEqual(r["cached_bytes"], 0)

    def test_first_load_budget_and_failure_are_not_replayed(self):
        a = sparse.kron(chain(31), np.eye(3), format="csr")

        def run(loads, limit):
            return list(
                study(
                    a,
                    15,
                    6,
                    parts=[3],
                    loads=loads,
                    methods=["Nodal", "Schur"],
                    max_nodes=20,
                    repeat=1,
                    rtol=1e-10,
                    maxiter=limit,
                    cache_kib=[0, 1],
                    pilot=True,
                )
            )

        with patch("nhp.fem.schur._costs", return_value=(4, 1, 1)):
            rows = run(4, 100)
        self.assertEqual(len(rows), 14)
        self.assertTrue(all(r["passed"] for r in rows))
        for r in rows:
            self.assertAlmostEqual(r["cold_verified_ms"], r["cold_ms"] + r["verify_ms"])
            self.assertLessEqual(r["calibration_ms"], r["tune_ms"])
            if r["policy"] == "pilot":
                self.assertEqual(r["forecast_actions"], 3 * r["pilot_steps"])
                self.assertGreater(r["cached_bytes"], 0)
                self.assertLessEqual(r["cached_bytes"], 1024)
                control = next(q for q in rows if q["origin"] == r["origin"] and not q["cache_kib"])
                self.assertEqual(control["steps"], r["steps"])
        with patch.object(SchurPCG, "with_cache", side_effect=AssertionError("Useless pilot")):
            for loads, limit in ((1, 100), (4, 1)):
                trial = [r for r in run(loads, limit) if r["policy"] == "pilot"]
                self.assertEqual(len(trial), 4)
                self.assertTrue(all(not r["cached_bytes"] and not r["tune_ms"] for r in trial))
                self.assertTrue(all(r["passed"] == (limit == 100) for r in trial))

    def test_layer_cuts_preserve_xyz_and_match_explicit_interface(self):
        # One long y-to-z edge only. Permute whole nodes, not the xyz components.
        k = sparse.kron(chain(17), np.eye(3), format="lil")
        k[1, 20] = k[20, 1] = -0.05
        order = np.random.default_rng(5).permutation(17)
        dofs = (3 * order[:, None] + np.arange(3)).ravel()
        a = k.tocsr()[dofs][:, dofs]
        graph = node_graph(a, chunk=3)
        before = graph.copy()
        tags = layer_partition(graph, 3, seed=int(np.argmin(order)))
        assert_array_equal(np.unique(tags), [-1, 0, 1, 2])
        self.assertEqual((graph != before).nnz, 0)
        labels = np.repeat(tags, 3)
        g, i = np.flatnonzero(labels < 0), np.flatnonzero(labels >= 0)
        rows, cols = a.nonzero()
        coupled = (labels[rows] >= 0) & (labels[cols] >= 0)
        assert_array_equal(labels[rows[coupled]], labels[cols[coupled]])
        dense = a.toarray()
        c = dense[np.ix_(g, g)]
        b = dense[np.ix_(i, g)]
        schur = c - b.T @ np.linalg.solve(dense[np.ix_(i, i)], b)
        rhs = np.column_stack([labels >= 0, labels < 0]).astype(float)
        reference = splu(a.tocsc()).solve(rhs)
        for method in ("jacobi", "principal"):
            solver = SchurPCG(a, labels, preconditioner=method)
            eye = np.eye(len(g))
            assert_allclose(solver.operator @ eye, schur, atol=1e-13)
            v = np.arange(len(g), dtype=float)
            expected = np.linalg.solve(c, v) if method == "principal" else v / np.diag(c)
            assert_allclose(solver._precondition(v), expected)
            out = solver.solve(rhs, rtol=1e-11)
            self.assertTrue(out.converged)
            assert_allclose(out.x, reference, atol=1e-9, rtol=1e-10)

    def test_undirected_layers_and_impossible_cuts(self):
        upper = sparse.triu(chain(9), k=1)
        labels = layer_partition(upper, 5, seed=4)
        assert_array_equal(labels[1::2], -np.ones(4))
        assert_array_equal(np.sort(labels[::2]), np.arange(5))
        with self.assertRaisesRegex(ValueError, "layers"):
            layer_partition(upper, 5, seed=4, peripheral=False)
        with self.assertRaisesRegex(ValueError, "connected"):
            layer_partition(sparse.eye(6), 2)
        with self.assertRaisesRegex(ValueError, "layers"):
            layer_partition(sparse.csr_matrix(np.ones((6, 6))), 2)
        for parts, seed in ((2, 9), (2, -1), (1, 0), (3.2, 1), (True, 0), (6, 0)):
            with self.assertRaises(ValueError):
                layer_partition(upper, parts, seed=seed)

    def test_graph_study_has_common_loads_and_unrepeated_controls(self):
        a = sparse.kron(chain(31), np.eye(3), format="csr")
        options = dict(
            parts=[2, 3],
            methods=["Nodal", "SuperLU", "SuperLU-Symmetric", "Schur", "Schur-Principal"],
            max_nodes=20,
            loads=2,
            repeat=1,
            rtol=1e-10,
            maxiter=100,
        )
        rows = list(study(a, 15, 6, **options))
        self.assertEqual(len(rows), 22)
        for r in rows:
            self.assertEqual((r["n"], r["columns"]), (39, 2))
            self.assertTrue(r["passed"])
            self.assertLess(r["forward"], 1e-8)
            self.assertAlmostEqual(r["cold_ms"], r["partition_ms"] + r["total_ms"])
            if r["parts"]:
                self.assertGreaterEqual(r["imbalance"], 1)
                self.assertGreater(r["largest_nnz"], 0)
                self.assertGreaterEqual(r["interior_nnz"], r["largest_nnz"])
                self.assertEqual(
                    r["factor_nnz"] > r["interior_nnz"], r["method"] == "Schur-Principal"
                )
            else:
                self.assertEqual((r["partition_ms"], r["interface"]), (0, 0))

    def test_overlapping_sparse_traces_match_explicit_schur_and_dense_projection(self):
        # Six interface nodes, permuted numbering and overlapping coarse supports.
        order = np.random.default_rng(41).permutation(13)
        a = chain(13)[order][:, order]
        labels = np.array([0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5, -1, 6])[order]
        z = np.array([[1.0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 1, 2], [0, 0, 1], [1, 0, 1]])
        ref = SchurPCG(a, labels, coarse=z)
        scaled = sparse.csr_matrix(z * [1e-6, 1.0, 1e6])
        before = scaled.copy()
        solver = SchurPCG(a, labels, coarse=scaled)
        assert_array_equal(scaled.toarray(), before.toarray())
        g, i = solver.interface, np.flatnonzero(labels >= 0)
        d, b = a[g][:, g].toarray(), a[i][:, g].toarray()
        s = d - b.T @ np.linalg.solve(a[i][:, i].toarray(), b)
        assert_allclose(solver._st.toarray(), s @ solver._t.toarray(), atol=1e-13)
        eye = np.eye(len(g))
        m = solver._precondition(eye)
        assert_allclose(m, ref._precondition(eye), atol=1e-12)
        assert_allclose(m, m.T, atol=1e-13)
        self.assertGreater(np.linalg.eigvalsh(m)[0], 0)
        self.assertGreater(solver.coarse_factor_nnz, 0)
        u = np.arange(13.0)
        u[g] = z @ np.array([2.0, -1.0, 3.0])
        out = solver.solve(a @ u)
        self.assertEqual(out.steps[0], 0)
        assert_allclose(out.x, u, atol=1e-12)

    def test_sparse_trace_rank_checks_and_no_global_dense_basis(self):
        a = chain(62)
        labels = np.full(62, -1)
        labels[0] = labels[-1] = 0
        # All 30 columns are active at the same subdomain. Exercise chunking.
        z = np.vstack([np.eye(30), np.eye(30)])
        z[0] = 1
        rng = np.random.default_rng(3)
        b = rng.normal(size=(62, 2))
        with patch("nhp.fem.schur._coarse", side_effect=AssertionError("dense basis")):
            solver = SchurPCG(a, labels, coarse=sparse.csc_matrix(z), preconditioner="principal")
        self.assertLess(solver.trace_bytes, 2 * z.nbytes)
        assert_allclose(solver.solve(b, rtol=1e-11).x, np.linalg.solve(a.toarray(), b), atol=1e-8)
        for delta in (0.0, 1e-9):
            modes = np.column_stack([z[:, 0], z[:, 0] + delta * z[:, 1]])
            with self.assertRaises(ArithmeticError):
                SchurPCG(a, labels, coarse=sparse.csr_matrix(modes))
        for bad in (z[:-1], z * 0, z * 1j, z * np.nan):
            with self.assertRaises(ValueError):
                SchurPCG(a, labels, coarse=sparse.csr_matrix(bad))

    def test_matrix_free_action_permuted_and_nonconsecutive_labels(self):
        order = [4, 5, 1, 7, 3, 2, 0, 6]
        labels = np.array([20, 20, -1, 30, 30, -1, 10, 10])[order]
        a = chain()[order][:, order]
        solver = SchurPCG(a, labels)
        interior = np.flatnonzero(labels >= 0)
        g = np.flatnonzero(labels == -1)
        assert_array_equal(solver.interface, g)
        dense = a.toarray()
        block = dense[np.ix_(interior, interior)]
        edge = dense[np.ix_(interior, g)]
        schur = dense[np.ix_(g, g)] - edge.T @ np.linalg.solve(block, edge)
        assert_allclose(solver.operator @ np.eye(len(g)), schur, atol=1e-13)
        u = np.arange(1.0, 9.0)
        assert_allclose(solver.solve(a @ u).x, u, atol=1e-12)

    def test_shared_factors_mixed_rhs_and_zero_load(self):
        a = chain()
        b = np.arange(8.0)
        loads = np.column_stack([b, b * 0, b[::-1] * 1e-16])
        original = loads.copy()
        with patch("nhp.fem.schur.splu", wraps=splu) as factor:
            solver = SchurPCG(a, [0, 0, -1, 1, 1, -1, 2, 2], preconditioner="principal")
            self.assertEqual(factor.call_count, 4)
            out = solver.solve(loads)
            self.assertTrue(out.converged)
            self.assertEqual(out.steps[1], 0)
            assert_array_equal(loads, original)
            assert_array_equal(out.x[:, 1], 0)
            ref = np.linalg.solve(a.toarray(), loads)
            assert_allclose(out.x, ref, rtol=1e-12, atol=0)
            assert_allclose(solver.solve(b).x, ref[:, 0])
            self.assertEqual(factor.call_count, 4)

    def test_coarse_trace_recovers_the_exact_direction(self):
        a = chain()
        labels = [0, 0, -1, 1, 1, -1, 2, 2]
        x = np.arange(1.0, 9.0)
        trace = x[[2, 5]]
        out = SchurPCG(a, labels, coarse=trace).solve(a @ x)
        self.assertTrue(out.converged)
        self.assertEqual(out.steps[0], 0)
        assert_allclose(out.x, x, atol=1e-13)
        with self.assertRaises(ValueError):
            SchurPCG(a, labels, coarse=np.column_stack([trace, trace]))

    def test_true_residual_after_roundoff_and_isolated_subdomain(self):
        a = sparse.csr_matrix([[1.0, 1e-13, 0], [0, 1, 0], [0, 0, 2]])
        for limit in (0, 8):
            out = SchurPCG(a, [0, -1, 1], cache_bytes=limit).solve(np.ones(3), rtol=1e-14)
            self.assertTrue(out.converged)
            self.assertGreater(out.restarts[0], 0)
            assert_allclose(a @ out.x, 1, atol=1e-14, rtol=0)

    def test_budget_returns_full_solution_and_checks_both_residuals(self):
        a = sparse.block_diag([[[1e12, 1e3], [1e3, 1.0]], [[2.0]]], format="csr")
        b = np.array([1e12, 0.0, 0.0])
        solver = SchurPCG(a, [-1, -1, 0])
        out = solver.solve(b, maxiter=1)
        self.assertFalse(out.converged)
        self.assertLess(out.residual[0], 1e-8)
        self.assertGreater(out.scaled_residual[0], 1e-5)
        self.assertTrue(solver.solve(b).converged)

    def test_partition_and_input_checks(self):
        a = chain(3)
        for labels in ([0, 1, -1], [-1, -1, -1], [0, 0, 0], [1, -2, -1], [0, -1], [0.1, -1, 1]):
            with self.assertRaises(ValueError):
                SchurPCG(a, labels)
        labels = [0, -1, 1]
        for matrix in (-a, a.toarray(), sparse.triu(a), a * 1j, a * np.nan):
            with self.assertRaises(ValueError):
                SchurPCG(matrix, labels)
        with self.assertRaises(ValueError):
            SchurPCG(a, labels, preconditioner="invalid")
        solver = SchurPCG(a, labels)
        for b in ([1], np.ones((3, 0)), [1, 2, 1j], [1, np.inf, 2]):
            with self.assertRaises(ValueError):
                solver.solve(b)
        for options in (dict(rtol=0), dict(maxiter=-1), dict(maxiter=True)):
            with self.assertRaises(ValueError):
                solver.solve(np.ones(3), **options)
        with self.assertRaises(ValueError):
            partition(4, 2, 3)

    def test_indefinite_interior_and_interface_are_rejected(self):
        a = sparse.csr_matrix([[1.0, 2, 0], [2, 1, 0], [0, 0, 2]])
        with self.assertRaisesRegex(ArithmeticError, "positive definite"):
            SchurPCG(a, [0, 0, -1])
        with self.assertRaisesRegex(ArithmeticError, "curvature"):
            SchurPCG(a, [0, -1, 1]).solve([0, 1, 0])

    @unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem")
    def test_h8_section_and_independent_reference(self):
        labels = partition(8, 2, 2)
        self.assertEqual(sum(labels == -1), 27)
        for manufactured in (False, True):
            model, modes = beam(8, 2, 3, manufactured)
            for method in METHODS:
                row = measure(model, labels, modes, 2, method, 1, 1e-10, 400, probe=True)
                self.assertTrue(row["passed"])
                self.assertLess(row["forward"], 1e-6)
                self.assertLess(row["output"], 1e-6)
                if method.startswith("Schur"):
                    self.assertGreater(row["action_us"], 0)
                    self.assertGreater(row["precondition_us"], 0)
                    multi = measure(
                        model, labels, modes, 2, method, 1, 1e-10, 400, batch_size=3, cache_kib=64
                    )
                    self.assertTrue(multi["passed"])
                    self.assertEqual(multi["batch_size"], 3)
                    self.assertLess(multi["forward"], 1e-6)
