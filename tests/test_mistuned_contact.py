"""Eight real H8 sectors when cached, plus synthetic physical port tests without downloads."""

import unittest
from importlib.util import find_spec

import numpy as np

from papers.geometry import MESH
from papers.mistuning import DIRECTION, Ring, kernels, spatial
from research.mistuning.contact import SCATTER, Flexibility, Structure


class PhysicalPortTests(unittest.TestCase):
    def test_complex_drive_and_output_phase(self):
        kernel = np.zeros((2, 8, 3, 8, 3), complex)
        for i in range(8):
            kernel[1, i, 0, (i - 1) % 8, 2] = 1 + 2j
            kernel[1, i, 2, i, 2] = 2 - 1j
        force = np.arange(1, 9) * np.exp(-1j * np.arange(8) * 0.2)
        ring = Ring(kernel, drive=force)
        q = ring.q0.reshape(ring.shape)
        np.testing.assert_allclose(q[:, 1, 0, 0] - 1j * q[:, 1, 1, 0], (1 + 2j) * np.roll(force, 1))
        np.testing.assert_allclose(ring.y0, (2 - 1j) * force)
        with self.assertRaises(ValueError):
            Ring(kernel, single=True)
        with self.assertRaises(ValueError):
            Ring(kernel, drive=[1] * 7)
        with self.assertRaises(ValueError):
            Ring(kernel, drive=[np.nan] * 8)
        for delta in ([-1] * 8, [1] * 7, [np.inf] * 8, [1j] * 8):
            with self.assertRaises(ValueError):
                Structure(delta)


@unittest.skipUnless(
    find_spec("skfem") and MESH.is_file(), "requires cached NDCSI4 H8 mesh and scikit-fem"
)
class MistunedContactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Structure(np.zeros(8)).condense(2700, 5)
        cls.changed = Structure(SCATTER).condense(2700, 5)
        cls.p = 0.1 * (1 + 0.1 * np.roll(DIRECTION, 1))

    def test_tuned_full_structure_and_wave_assembly(self):
        wave = kernels(2700, 5)
        expected = spatial(wave)
        self.assertLess(
            np.linalg.norm(self.base.kernel - expected) / np.linalg.norm(expected), 1e-8
        )
        force = (1 + 0.03 * DIRECTION) * np.exp(1j * (np.pi / 2 * np.arange(8) + 0.15 * DIRECTION))
        ref = Ring(wave, drive=force).solve(self.p)
        full = self.base.solve(self.p, force)
        np.testing.assert_allclose(full.state.amplitude, ref.amplitude, rtol=0, atol=1e-7)
        np.testing.assert_allclose(full.state.sensitivity, ref.sensitivity, rtol=1e-7, atol=1e-7)
        self.assertLess(full.relative_residual, 1e-8)
        combined = self.changed.solve(self.p, force)
        self.assertAlmostEqual(combined.state.amplitude[0], 57.152741, places=5)
        self.assertLess(combined.work_error, 1e-7)

    def test_material_and_preload_together_open_one_joint(self):
        controls = (
            self.base.solve(self.p),
            self.changed.solve(np.full(8, 0.1)),
            self.changed.solve(0.1 * (1 + 0.1 * DIRECTION)),
        )
        for c in controls:
            self.assertGreater(c.minimum.min(), 0)
            np.testing.assert_array_equal(c.separation, np.zeros(8))
        h3 = self.changed.truncate(3).solve(self.p)
        h5 = self.changed.solve(self.p)
        np.testing.assert_array_equal(np.flatnonzero(h5.separation > 0), [4])
        self.assertAlmostEqual(h5.separation[4], 0.050545916, places=6)
        self.assertLess(abs(h3.separation[4] - h5.separation[4]), 2e-5)
        self.assertEqual(h5.state.amplitude.argmax(), 7)
        self.assertLess(h5.minimum[4], -1e-3)
        self.assertLess(h5.relative_residual, 1e-8)
        self.assertLess(h5.work_error, 1e-7)
        self.assertGreater(h5.work.min(), 0)
        with self.assertRaises(ValueError):
            self.changed.truncate(6)

    def test_pressure_tangent_survives_material_changes(self):
        base = self.changed.solve(self.p)
        step = 1e-5
        plus = self.changed.solve(self.p + step * DIRECTION, seed=base.state.q)
        minus = self.changed.solve(self.p - step * DIRECTION, seed=base.state.q)
        fd = (plus.state.amplitude - minus.state.amplitude) / (2 * step)
        np.testing.assert_allclose(base.state.sensitivity @ DIRECTION, fd, atol=2e-6, rtol=0)

    def test_tuned_transfer_hides_a_large_physical_residual(self):
        # Deliberately use the wrong linear model. Its reduced balance alone appears fine.
        model = self.changed.model
        wrong = Flexibility(model, 2700, self.base.kernel, self.base.blocks)
        state = Ring(wrong.kernel).solve(self.p)
        self.assertLess(state.residual, 1e-9)
        with self.assertRaisesRegex(ArithmeticError, "full ring FE residual"):
            wrong.verify(state, self.p)
