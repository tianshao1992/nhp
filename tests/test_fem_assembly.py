"""T4 质量、刚度、能量与 CPU/GPU 对照 / No external meshes required."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from nhp.fem import FEMatrices, assemble_t4

X = np.vstack((np.zeros(3), np.eye(3), np.ones(3)))
CELLS = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
MATERIAL = dict(young=10.0, poisson=0.25, density=6.0)


class AssemblyInputTests(unittest.TestCase):
    def test_reject_invalid_mesh_before_loading_backend(self):
        for x, cells in (
            (X[:, :2], CELLS),
            (X.astype(complex), CELLS),
            (np.full_like(X, np.nan), CELLS),
            (X, CELLS.astype(float)),
            (X, CELLS[:, :3]),
            (X, CELLS[:0]),
            (X, CELLS[:1]),
            (X[:4], [[-1, 1, 2, 3]]),
            (X[:4], [[0, 1, 2, 4]]),
            (X[:4], [[0, 2, 1, 3]]),
            (np.zeros((4, 3)), CELLS[:1]),
        ):
            with self.subTest(cells=cells), self.assertRaises(ValueError):
                assemble_t4(x, cells, backend="warp", **MATERIAL)

    def test_reject_invalid_material_and_unknown_backend(self):
        for values in (
            dict(young=-1),
            dict(young=np.inf),
            dict(poisson=-1),
            dict(poisson=0.5),
            dict(density=0),
            dict(density=np.nan),
            dict(backend="unknown"),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                assemble_t4(X, CELLS, **(MATERIAL | values))

    def test_restrict_keeps_physical_order_and_damping(self):
        labels = [(4, 1), (3, 1), (2, 1)]
        fe = FEMatrices(
            M=np.diag([1, 2, 3]), C=np.arange(9).reshape(3, 3), K=np.eye(3), dofs=labels
        )
        fixed = fe.restrict([2, 0])
        self.assertEqual(fixed.index(2, 1), 0)
        np.testing.assert_array_equal(fixed.C.toarray(), [[8, 6], [2, 0]])
        np.testing.assert_array_equal(fixed.M.toarray(), np.diag([3, 1]))
        for bad in ([], [0.0], [-1], [3], [1, 1], [True]):
            with self.assertRaises(ValueError):
                fe.restrict(bad)

    def test_missing_cpu_dependency_has_install_name(self):
        with patch.dict("sys.modules", skfem=None):
            with self.assertRaisesRegex(ModuleNotFoundError, "scikit-fem"):
                assemble_t4(X, CELLS, **MATERIAL)


@unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem required")
class AssemblyTests(unittest.TestCase):
    def test_single_element_consistent_mass_and_elastic_energy(self):
        x = X[:4]
        with patch.dict("sys.modules", warp=None):
            fe = assemble_t4(x, CELLS[:1], **MATERIAL)
        # V = 1/6, ρV = 1, λ = μ = 4. 2U/V is λ+2μ in extension, μ in shear.
        mass = np.kron((np.eye(4) + 1) / 20, np.eye(3))
        np.testing.assert_allclose(fe.M.toarray(), mass, atol=1e-15)
        for axis, modulus in [(0, 12), (1, 4)]:
            u = np.zeros_like(x)
            u[:, axis] = x[:, 0]
            self.assertAlmostEqual(u.ravel() @ fe.K @ u.ravel(), modulus / 6)

    def test_shared_nodes_and_rigid_modes(self):
        fe = assemble_t4(X, CELLS, **MATERIAL)
        self.assertAlmostEqual(fe.M.sum() / 3, 3)
        self.assertEqual(fe.C.nnz, 0)
        for a in (fe.M, fe.K):
            self.assertIsInstance(a, csr_matrix)
            self.assertEqual(a.shape, (15, 15))
            np.testing.assert_allclose(a.toarray(), a.T.toarray(), atol=1e-14)
        for axis in np.eye(3):
            for u in (np.tile(axis, len(X)), np.cross(axis, X).ravel()):
                np.testing.assert_allclose(fe.K @ u, 0, atol=1e-14)

    @unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
    def test_warp_matches_cpu_on_skew_mesh(self):
        import warp as wp

        if not wp.is_cuda_available():
            self.skipTest("CUDA device required")
        x = X @ np.array([[2, 0.1, 0.2], [0, 1.5, 0.3], [0.5, 0, 1]]) + [3, 4, 5]
        cpu = assemble_t4(x, CELLS, **MATERIAL)
        gpu = assemble_t4(x, CELLS, **MATERIAL, backend="warp")
        # Clamp the first face, retaining translations of the last two nodes.
        cpu_hz, gpu_hz = (
            fe.restrict(np.arange(9, 15)).to_model().natural_frequencies() for fe in (cpu, gpu)
        )
        self.assertTrue((cpu_hz > 0).all())
        np.testing.assert_allclose(cpu_hz, gpu_hz, rtol=1e-12)
        for a, b in ((cpu.K, gpu.K), (cpu.M, gpu.M)):
            np.testing.assert_allclose(a.toarray(), b.toarray(), atol=1e-13, rtol=1e-12)
