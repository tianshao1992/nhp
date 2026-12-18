"""降阶计时与误差检查 / No benchmark CSV, CUDA or downloads required."""

import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from scipy.sparse import diags

from nhp.fem import FEMatrices
from research.cuda_fem.reduction_benchmark import Case, benchmark, shroud
from research.sector_mesh.mesh import INPUTS, OUT

MESH = OUT / Path(INPUTS[8][0]).name


class ReductionBenchmarkTests(unittest.TestCase):
    def setUp(self):
        # 位移次序故意打乱 / Two physical ports and three interior coordinates.
        fe = FEMatrices(M=np.eye(5), K=diags([-1.0, 3.0, -1.0], [-1, 0, 1], shape=(5, 5)))
        b = np.array([4, 1])
        w = 0.3
        load = np.array([1.0, -0.3j])
        z = (fe.K - w**2 * fe.M).toarray()
        reference = np.linalg.solve(z, np.eye(5)[:, b] @ load)[b]
        self.case = Case("tiny", fe, b, 1, w, load, reference)

    def test_separate_first_call_and_cpu_projection(self):
        rows = benchmark(self.case, repeat=2)
        self.assertEqual([r["trial"] for r in rows], [0, 1, 2])
        for row in rows:
            self.assertEqual(row["backend"], "SuperLU")
            self.assertAlmostEqual(row["basis_s"] + row["projection_s"], row["total_s"])
            self.assertLessEqual(row["static_s"] + row["modes_s"], row["basis_s"])
            self.assertLess(row["port_error"], 1e-12)
            self.assertLess(row["subspace_error"], 1e-12)

    def test_reject_invalid_repeat_or_reference(self):
        with self.assertRaises(ValueError):
            benchmark(self.case, repeat=0)
        self.case.reference *= 1.01
        with self.assertRaises(ArithmeticError):
            benchmark(self.case, repeat=1)

    @unittest.skipUnless(MESH.is_file() and find_spec("skfem"), "Requires cached H8 and scikit-fem")
    def test_shroud_keeps_all_nodal_translations_and_full_port_matrix(self):
        case = shroud()
        self.assertEqual(case.fe.K.shape, (1560, 1560))
        self.assertEqual(len(np.unique(case.boundary)), 96)
        self.assertEqual(case.reference.shape, (96, 96))
        np.testing.assert_allclose(case.reference, case.reference.T, rtol=1e-8, atol=1e-15)
        for row in benchmark(case, repeat=1):
            self.assertEqual(row["reduced"], 210)
            self.assertLess(row["port_error"], 1e-8)
