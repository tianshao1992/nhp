"""EO4 计时边界、误差门槛与后端隔离 / No network or GPU required."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from papers import disk as model
from papers import geometry
from papers.response import solve
from research.sector_mesh import benchmark

METHODS = [("skfem", "cpu"), ("warp", "cpu"), ("warp", "cuda:0")]


class ComparisonTests(unittest.TestCase):
    def test_rotate_after_warmup_and_compare_all_coefficients(self):
        def trial(t):
            return np.ones(8), dict(
                total_ms=t, cached_solve_ms=t / 20, loss_uJ=1, open=0, slip=1, stick=0
            )

        times = [90, 80, 70, 2, 3, 1, 9, 3, 6, 2, 4, 6]
        with (
            patch.object(benchmark, "measure", side_effect=map(trial, times)),
            patch("builtins.print"),
        ):
            rows, summary = benchmark.compare(0.5, 5, METHODS, repeat=3)
        order = [(r["backend"], r["device"]) for r in rows]
        a, b, c = METHODS
        self.assertEqual(order, [a, b, c, b, c, a, c, a, b, a, b, c])
        self.assertEqual([r["total_ms"] for r in summary], [2, 4, 6])
        self.assertEqual([r["q_error"] for r in summary], [0, 0, 0])

        wrong, state = trial(1)
        wrong[-1] += 0.001
        with patch.object(benchmark, "measure", side_effect=[trial(1), (wrong, state)]):
            with self.assertRaisesRegex(ArithmeticError, "warp cpu mismatch"):
                benchmark.compare(0.5, 5, METHODS)


@unittest.skipUnless(geometry.MESH.is_file() and find_spec("skfem"), "cached H8 and scikit-fem")
class ShroudBenchmarkTests(unittest.TestCase):
    def test_assembly_keys_and_energy_recovery_without_reassembly(self):
        # 用真实 CPU 装配检查调度，独立于 Warp 安装 / Exercise the cache keys without CUDA.
        assemble = geometry.assemble
        model.modes.cache_clear()
        model.geometry.cache_clear()
        self.addCleanup(model.modes.cache_clear)
        self.addCleanup(model.geometry.cache_clear)
        with patch.object(
            geometry, "assemble", side_effect=lambda x, c, **kw: assemble(x, c)
        ) as fe:
            systems = [model.problem(backend=b, device=d) for b, d in METHODS]
            self.assertEqual([tuple(c.kwargs.values()) for c in fe.call_args_list], METHODS)
            self.assertEqual(len({id(hb.model.sectors[1]) for hb in systems}), 3)
            hb = systems[-1]
            self.assertIs(hb.model.sectors[1], hb.model.sectors[3])
            self.assertEqual(hb.device.type, "cpu")
            model.modes.cache_clear()
            model.geometry.cache_clear()
            work = benchmark.energy(hb, 2800, solve(hb, 2800))
            self.assertLess(work["relative_defect"], 1e-5)
            self.assertEqual(fe.call_count, 3)

    def test_uncached_assembly_and_cached_nonlinear_solve(self):
        with patch.object(geometry, "assemble", wraps=geometry.assemble) as fe:
            for _ in range(2):
                _, row = benchmark.measure(0.05, 5, "skfem", "cpu")
                self.assertEqual(model.modes.cache_info().misses, 2)
                self.assertAlmostEqual(row["axial_jump_um"], 8.020178413, places=6)
                self.assertAlmostEqual(row["loss_uJ"], 0.539346448, places=6)
                self.assertLess(row["residual_N"], 1e-9)
                self.assertLess(row["work_defect"], 1e-5)
            self.assertEqual(fe.call_count, 2)
