"""Synthetic FE matrices, projection and physical DOF agreement through the HB solver."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.sparse import csr_matrix, eye

from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver
from nhp.fem.abaqus import read_abaqus
from nhp.fem.ansys import read_ansys
from nhp.fem.matrices import FEMatrices
from nhp.forces import Gap

DATA = Path(__file__).resolve().parents[1] / "nhp" / "models" / "fem"


def contact(model, drive, stop, method):
    load = HarmonicLoad((drive,), sine=1)
    gap = Gap((stop,), g=0.02, k=100, integration="event")
    return HarmonicBalance(model, load, gap, HBConfig(harmonics=3, samples=256, derivatives=method))


class FEMTests(unittest.TestCase):
    def test_same_contact_solution_in_different_equation_orders(self):
        direct = Model(M=[[2, 0], [0, 1]], C=[[0.4, -0.1], [-0.1, 0.3]], K=[[40, -10], [-10, 20]])
        ansys = read_ansys(
            DATA / "M.mtx", DATA / "K.mtx", DATA / "C.mtx", dofs=[(41, "UX"), (7, "UY")]
        )
        abaqus = read_abaqus(DATA / "toy_MASS1.mtx", DATA / "toy_STIF1.mtx", DATA / "toy_DMPV1.mtx")
        self.assertEqual(ansys.index(41, "UX"), 0)
        self.assertEqual(abaqus.index(41, 1), 1)
        expected = NewtonSolver(contact(direct, 0, 1, "analytic"), max_err=1e-11).solve_w_X(2.5)
        for fe, x, y in [(ansys, "UX", "UY"), (abaqus, 1, 2)]:
            i, j = fe.index(41, x), fe.index(7, y)
            model = fe.to_model()
            np.testing.assert_allclose(model.natural_frequencies(), direct.natural_frequencies())
            for method in ("ad", "analytic"):
                with self.subTest(backend=method, drive=i):
                    problem = contact(model, i, j, method)
                    solver = NewtonSolver(problem, max_iter=24, max_err=1e-11)
                    q = solver.solve_w_X(2.5)
                    self.assertLess(solver.last_info.residual_norm, 1e-10)
                    self.assertGreater(problem.aft.x_time.max().item(), 0.02)
                    # 比较物理节点，不能按文件行号直接比较 / Compare physical, not file order.
                    ordered = q.reshape(4, 2, 2)[..., [i, j]]
                    torch.testing.assert_close(
                        ordered, expected.reshape(4, 2, 2), rtol=1e-11, atol=1e-13
                    )

    def test_imported_contact_continues_through_two_turning_points(self):
        fe = read_abaqus(DATA / "toy_MASS1.mtx", DATA / "toy_STIF1.mtx", DATA / "toy_DMPV1.mtx")
        problem = contact(fe.to_model(), fe.index(41, 1), fe.index(7, 2), "analytic")
        branch = FrequencySweep(
            start=2.5,
            stop=3,
            endpoints=True,
            arc_len=0.04,
            max_iter=24,
            max_err=1e-11,
            newton_options={"max_err": 1e-11},
        ).solve(problem)
        self.assertIsNone(branch.failure)
        self.assertEqual(branch.values[-1], 3)
        self.assertEqual(np.count_nonzero(np.diff(np.sign(np.diff(branch.values)))), 2)
        self.assertAlmostEqual(branch.amplitude[-1, 0], 0.04155671262, places=9)

    def test_projection_uses_the_same_basis_for_all_operators(self):
        fe = FEMatrices(
            M=np.diag([1, 2, 4]),
            K=np.diag([70, 50, 40]),
            C=[[1, 2, 0], [-2, 1, 0], [0, 0, 3]],
            dofs=[(i, 1) for i in range(1, 4)],
        )
        v = np.array([[1, 0], [0.5, 0.5], [0, 1]])
        for basis in (v, csr_matrix(v)):
            reduced = fe.project(basis)
            self.assertIsNone(reduced.dofs)
            with self.assertRaisesRegex(ValueError, "DOF map"):
                reduced.index(1, 1)
            for name in ("M", "K", "C"):
                original = getattr(fe, name).toarray()
                np.testing.assert_allclose(getattr(reduced, name).toarray(), v.T @ original @ v)

    def test_large_inputs_stay_sparse_until_reduced(self):
        n = 100_000
        fe = FEMatrices(M=eye(n), K=eye(n) * 4)
        with patch.object(
            csr_matrix, "toarray", side_effect=AssertionError("unexpected dense array")
        ):
            with self.assertRaisesRegex(MemoryError, "physical matrix"):
                fe.to_model()
            reduced = fe.project(eye(n, 2, format="csr"))
        self.assertEqual(reduced.to_model().harmonics(4).get_A(1.0).shape, (1, 16, 16))
        with self.assertRaisesRegex(MemoryError, "HB matrix"):
            reduced.to_model(max_matrix_bytes=2047).harmonics(4)

    def test_invalid_matrix_map_and_basis_are_rejected(self):
        for bad in (
            np.eye(3),
            np.ones((2, 3)),
            np.eye(2) * 1j,
            eye(2) * 1j,
            [[1, np.nan], [0, 1]],
            [[1, np.inf], [0, 1]],
        ):
            with self.assertRaises(ValueError):
                FEMatrices(M=np.eye(2), K=bad)
        for dofs in ([(1, 1)], [(1, 1), (1, 1)]):
            with self.assertRaisesRegex(ValueError, "unique"):
                FEMatrices(M=np.eye(2), K=np.eye(2), dofs=dofs)
        fe = FEMatrices(M=eye(2), K=eye(2))
        for basis in (np.eye(3), np.ones((2, 0)), np.ones((2, 3)), np.ones(2), np.eye(2) * 1j):
            with self.assertRaises(ValueError):
                fe.project(basis)
        for nh in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                fe.to_model().harmonics(nh)
