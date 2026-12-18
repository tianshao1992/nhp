"""T4 与 C3D8 装配 / Synthetic CPU and optional CUDA checks without external meshes."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from nhp.fem import assemble_h8, assemble_t4

MATERIAL = dict(young=10.0, poisson=0.25, density=6.0)
CUBE = np.array(
    [
        [0.0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ]
)
CELL = np.arange(8)[None, :]


class InputTests(unittest.TestCase):
    def test_invalid_hexes_before_optional_imports(self):
        # 中心为正但一个积分点翻转 / A positive centre determinant is insufficient.
        folded = CUBE.copy()
        folded[6] = 0.25
        for x, cells in [
            (CUBE, CELL[:, :4]),
            (CUBE, CELL[:, [0, 3, 2, 1, 4, 7, 6, 5]]),
            (folded, CELL),
            (CUBE, np.vstack((CELL, [0, 1, 2, 3, 4, 5, 6, 6]))),
        ]:
            with self.subTest(cells=cells), self.assertRaises(ValueError):
                assemble_h8(x, cells, backend="warp", **MATERIAL)

    def test_reject_incompatible_device(self):
        for backend, device in [("skfem", "cuda:0"), ("warp", "cuda:-1"), ("warp", "gpu")]:
            with self.subTest(device=device), self.assertRaises(ValueError):
                assemble_h8(CUBE, CELL, backend=backend, device=device, **MATERIAL)


@unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem required")
class HexTests(unittest.TestCase):
    def test_consistent_mass_strain_and_rigid_modes(self):
        with patch.dict("sys.modules", warp=None):
            fe = assemble_h8(CUBE, CELL, **MATERIAL)
        # 三个方向的一维形函数乘积积分 / Each 1D mass entry is 1/3 or 1/6.
        same = CUBE[:, None] == CUBE[None, :]
        scalar_mass = MATERIAL["density"] * np.prod(np.where(same, 1 / 3, 1 / 6), axis=2)
        np.testing.assert_allclose(fe.M.toarray(), np.kron(scalar_mass, np.eye(3)), atol=1e-14)
        for axis, modulus in [(0, 12), (1, 4)]:
            u = np.zeros_like(CUBE)
            u[:, axis] = CUBE[:, 0]
            self.assertAlmostEqual(u.ravel() @ fe.K @ u.ravel(), modulus)
        for axis in np.eye(3):
            np.testing.assert_allclose(fe.K @ np.cross(axis, CUBE).ravel(), 0, atol=1e-14)
        # 全积分不应产生额外零能模态 / Only six rigid modes for the free cube.
        eigenvalues = np.linalg.eigvalsh(fe.K.toarray())
        np.testing.assert_allclose(eigenvalues[:6], 0, atol=1e-13)
        self.assertGreater(eigenvalues[6], 0.1)


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class WarpTests(unittest.TestCase):
    def test_cpu_device_independent_of_cuda_and_skfem(self):
        import warp as wp

        with patch.object(wp, "is_cuda_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                assemble_h8(CUBE, CELL, backend="warp", **MATERIAL)
            with patch.dict("sys.modules", skfem=None):
                fe = assemble_h8(CUBE, CELL, backend="warp", device="cpu", **MATERIAL)
        self.assertAlmostEqual(fe.M.sum() / 3, MATERIAL["density"])

    def compare(self, device):
        # 共面节点共享，改变两个顶点以检验非仿射映射 / Two warped hexes share one face.
        hexes = np.vstack((CUBE, CUBE[[1, 2, 5, 6]] + [1, 0, 0]))
        hexes[6] += [0.07, -0.08, 0.12]
        hexes[9] += [0.18, 0.07, 0.05]
        tets = np.vstack((np.zeros(3), np.eye(3), np.ones(3)))
        for build, x, cells in [
            (assemble_t4, tets, [[0, 1, 2, 3], [1, 2, 3, 4]]),
            (assemble_h8, hexes, [list(range(8)), [1, 8, 9, 2, 5, 10, 11, 6]]),
        ]:
            with self.subTest(element=build.__name__):
                cpu = build(x, cells, backend="skfem", device="cpu", **MATERIAL)
                warp = build(x, cells, backend="warp", device=device, **MATERIAL)
                for expected, actual in [(cpu.M, warp.M), (cpu.K, warp.K)]:
                    self.assertEqual(actual.dtype, np.float64)
                    np.testing.assert_allclose(
                        actual.toarray(), expected.toarray(), rtol=1e-12, atol=1e-13
                    )

    @unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem required")
    def test_cpu_matches_scikit_fem(self):
        self.compare("cpu")

    @unittest.skipUnless(find_spec("skfem"), "Optional scikit-fem required")
    def test_cuda_matches_scikit_fem(self):
        import warp as wp

        if not wp.is_cuda_available():
            self.skipTest("CUDA device required")
        self.compare("cuda:0")
