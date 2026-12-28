"""Independent phase, contact and full-ring checks, without downloads."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
from scipy import sparse

from papers import mistuning
from papers.geometry import MESH
from papers.mistuning import DIRECTION, Ring, compare, kernels, spatial


class MistuningTests(unittest.TestCase):
    def test_damped_wave_reciprocity(self):
        # Hermitian FE blocks, with different drive and observation ports.
        mass = sparse.eye(2)
        stiffness = sparse.csc_matrix([[2e8, 2e7j], [-2e7j, 1e8]])
        ports = np.array([[1, 0], [0, 1j], [1, 1], [0, 0.5]])
        forward = mistuning._transfer(mass, stiffness, ports, 9500)
        reverse = mistuning._transfer(mass, stiffness.conj(), ports.conj(), 9500)
        np.testing.assert_allclose(reverse, forward.T, atol=1e-14)
        self.assertGreater(np.max(abs(reverse - forward.conj().T)), 1e-3)
        # 先截取再转置会交换驱动与测量 / A cropped kernel loses the fourth load.
        rows = [0, 1, 3]
        self.assertGreater(np.max(abs(reverse[rows, :3] - forward[rows, :3].T)), 1e-3)

    def test_spatial_sign_and_normalization(self):
        # exp(-i n π/4) advances by one sector with the specified traveling-wave sign.
        kernel = np.zeros((2, 8, 3, 3), complex)
        kernel[0, :, 0, 0] = 1
        kernel[1, :, 0, 0] = np.exp(-1j * np.pi * np.arange(8) / 4)
        result = spatial(kernel)[:, :, 0, :, 0]
        np.testing.assert_allclose(result[0], np.eye(8), atol=1e-14)
        np.testing.assert_allclose(result[1], np.roll(np.eye(8), -1, axis=0), atol=1e-14)

    def test_independent_sliders_and_directional_tangent(self):
        # 各空间阶相同意味着扇区解耦 / No preload cross terms for independent sliders.
        kernel = np.tile([[1, 0, 1], [0, 1, 0], [1, 0, 1.2]], (2, 8, 1, 1))
        ring = Ring(kernel)
        preload = np.full(8, 0.1)
        state = ring.solve(preload)
        self.assertLess(state.residual, 1e-10)
        self.assertGreater(abs(state.sensitivity[0, 0]), 0.01)
        np.testing.assert_allclose(
            state.sensitivity, np.eye(8) * state.sensitivity[0, 0], atol=1e-12
        )
        step = 1e-5
        hi = ring.solve(preload + step * DIRECTION, state.q)
        lo = ring.solve(preload - step * DIRECTION, state.q)
        np.testing.assert_allclose(
            (hi.amplitude - lo.amplitude) / (2 * step), state.sensitivity @ DIRECTION, atol=1e-8
        )
        with self.assertRaises(ValueError):
            ring.solve([0.1] * 7)
        with self.assertRaises(ValueError):
            ring.solve(np.zeros(8))

    @unittest.skipUnless(
        find_spec("skfem") and MESH.is_file(),
        "requires scikit-fem and the cached NDCSI4 mesh",
    )
    def test_reciprocal_wave_and_static_cache(self):
        mistuning._sectors.cache_clear()
        with patch.object(mistuning, "splu", wraps=mistuning.splu) as factor:
            first = kernels(2700)
            self.assertEqual(factor.call_count, 5 * 4)
            first[0] = np.nan
            second = kernels(2800)
            self.assertEqual(factor.call_count, 5 * 4 + 5 * 3)
        direct = kernels(2800, reciprocal=False)
        np.testing.assert_allclose(second, direct, atol=1e-9, rtol=1e-9)
        loads = 0.5 * (1 + 0.10 * DIRECTION)
        fast, reference = (Ring(k).solve(loads) for k in (second, direct))
        for state in (fast, reference):
            self.assertLess(state.residual, 1e-9)
        np.testing.assert_allclose(fast.q, reference.q, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(fast.amplitude, reference.amplitude, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(fast.sensitivity, reference.sensitivity, atol=1e-9, rtol=1e-9)

    @unittest.skipUnless(
        find_spec("skfem") and MESH.is_file(),
        "requires scikit-fem and the cached NDCSI4 mesh",
    )
    def test_tuned_sector_and_full_ring(self):
        rows, slopes = compare(2800)
        self.assertAlmostEqual(np.mean([r["preload_N"] for r in rows]), 0.5)
        self.assertAlmostEqual(rows[0]["single_um"], 4.42381231, places=6)
        self.assertLess(rows[0]["sector_error_um"], 1e-8)
        self.assertAlmostEqual(rows[0]["ratio"], 1.007895, places=6)
        self.assertLess(max(r["abs_error_um_per_pp"] for r in slopes), 1e-8)
        # Tuned cyclic structure: a sector shift shifts both input and observation.
        matrix = np.array([[r[f"dA_dp{j}_um_per_N"] for j in range(1, 9)] for r in slopes])
        np.testing.assert_allclose(matrix, np.roll(matrix, (1, 1), axis=(0, 1)), atol=1e-10)
