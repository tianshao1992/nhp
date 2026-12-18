"""CPU 小系统核验计时与精度门槛 / No mesh download, Warp or GPU required."""

import unittest
from unittest.mock import patch

import numpy as np

from nhp.fem import FEMatrices
from research.cuda_fem import benchmark


def assemble():
    return FEMatrices(M=np.eye(6), K=np.diag(np.arange(1, 7) ** 2))


def system(fe):
    return fe.M, fe.K, 0.1 * fe.M, np.array([1, 0, 0, 0, 0, 0]), 0.5


class BenchmarkTests(unittest.TestCase):
    def test_modal_frequencies_and_complex_response(self):
        frequency, response, modal, forced = benchmark.solve(*system(assemble()))
        np.testing.assert_allclose(frequency, np.arange(1, 5) / (2 * np.pi))
        expected = 1 / (1 - np.pi**2 + 0.1j * np.pi)
        np.testing.assert_allclose(response, [expected, 0, 0, 0, 0, 0])
        self.assertLess(max(modal, forced), 1e-12)

    def test_rotate_backends_and_exclude_first_call(self):
        # 每行是一轮的装配耗时（ms）/ Times follow the actual rotated order.
        order = ["ABC", "BCA", "CAB", "ABC"]
        times = [[100, 200, 300], [1, 4, 2], [16, 8, 4], [4, 2, 8]]
        clock = []
        for names, durations in zip(order, times):
            for name, duration in zip(names, durations):
                # A 的最短装配配最长求解，确保总耗时取逐次之和的中位数。
                solve_ms = 8 if name == "A" and duration == 2 else 2
                clock.extend([0, duration, 1, solve_ms])

        methods = dict.fromkeys("ABC", assemble)
        with (
            patch.object(benchmark, "perf_counter", side_effect=np.cumsum(clock) / 1000),
            patch("builtins.print"),
        ):
            rows, summary = benchmark.compare(methods, system, repeat=3)
        self.assertEqual([r["backend"] for r in rows], list("".join(order)))
        self.assertEqual([r["run"] for r in rows], np.repeat(range(4), 3).tolist())
        self.assertEqual([r["backend"] for r in summary], list("ABC"))
        np.testing.assert_allclose([r["first_ms"] for r in summary], [100, 200, 300])
        np.testing.assert_allclose([r["q1_ms"] for r in summary], [3, 1.5, 6])
        np.testing.assert_allclose([r["median_ms"] for r in summary], [4, 2, 8])
        np.testing.assert_allclose([r["q3_ms"] for r in summary], [6, 3, 12])
        np.testing.assert_allclose([r["speedup"] for r in summary], [1, 2, 0.5])
        np.testing.assert_allclose([r["total_ms"] for r in summary], [11, 5, 11])
        np.testing.assert_allclose([r["total_speedup"] for r in summary], [1, 11 / 5, 1])

    def test_reject_matrix_drift_in_an_unforced_high_mode(self):
        # 前四阶频率和受迫解均相同，只有矩阵比较能发现错误。
        for matrix in ("M", "K"):
            with self.subTest(matrix=matrix):
                wrong = assemble()
                getattr(wrong, matrix)[-1, -1] *= 1.01
                methods = {"baseline": assemble, "changed": lambda: wrong}
                with self.assertRaisesRegex(ArithmeticError, "changed mismatch"):
                    benchmark.compare(methods, system, repeat=1)

    def test_positive_repeat_required(self):
        with self.assertRaisesRegex(ValueError, "repeat"):
            benchmark.compare({"baseline": assemble}, system, repeat=0)
