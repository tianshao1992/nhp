"""TD-45 unit checks. The optional local replay never contacts the network."""

import os
import unittest
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import sparse

from research.full_annulus import td45
from research.mistuning import aero, rotor67

ARCHIVE = Path(os.getenv("NHP_TD45", td45.DEFAULT))


class AeroTest(unittest.TestCase):
    def test_signed_order_interpolation_and_phase(self):
        # 16 supplied samples, including −11. Opposite waves need not be conjugates.
        vector = (1 + 2j) * aero.CFD + 2 - 3j
        values = aero.coefficients(vector)
        expected = 1j * 10880 * ((1 + 2j) * aero.ND + 2 - 3j)
        np.testing.assert_allclose(values, expected)
        self.assertEqual(values[0], 10880 * (3 + 2j))
        self.assertNotEqual(values[2], values[-2].conjugate())
        for nd in (-9, -7, -5, 5, 7, 9):
            self.assertEqual(values[nd], (values[nd - 1] + values[nd + 1]) / 2)
        for invalid in (vector[:-1], vector[:, None], np.full(16, np.nan)):
            with self.assertRaises(ValueError):
                aero.coefficients(invalid)

    def test_reject_external_excitation(self):
        payload = b"Engine Order = 2\nFrequency = 534.649597 [Hz]\n[Data]"
        with ZipFile(BytesIO(), "w") as data:
            data.writestr("td-45/ND_0.csv", payload)
            with self.assertRaisesRegex(ValueError, "motion-induced"):
                aero._pressures(data)

    def test_adjoint_equals_direct_complex_nodal_force(self):
        corners = np.array([[-1.0, -1.0, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
        x = np.vstack([corners, (corners + np.roll(corners, -1, axis=0)) / 2])
        panels = np.arange(8)[None, :]
        phi = np.tile([0.0, 0.0, 1.0], 8)
        weights = aero.work_weights(x, panels, phi, x)
        self.assertAlmostEqual(weights.sum(), -4.0)
        x[5, 2] = 0.08
        phi = np.linspace(-1, 2, 24)
        v = np.arange(8) ** 2 + 1j * x[:, 0]
        force, _ = rotor67.pressure(x, panels, np.column_stack([x, v.real, v.imag]))
        self.assertAlmostEqual(aero.work_weights(x, panels, phi, x) @ v, phi @ force)
        with self.assertRaisesRegex(ValueError, "neighbor"):
            aero.work_weights(x, panels, phi, x, neighbors=0)

    def test_root_reaction_removes_constraint_part(self):
        # Single moving root with four free interior displacements. Diagonal Kff, Mff.
        k = np.diag([9.0, 4.0, 7.0, 8.0, 10.0])
        k[0, 1:] = k[1:, 0] = [-2.0, -1.0, -1.0, -1.0]
        m = sparse.diags([1.0, 2.0, 1.0, 1.0, 1.0])
        trace = sparse.eye(5, format="csr")[:, 1:]
        phi, w, hz, residual = aero._first_mode(sparse.csr_matrix(k), m, trace, 1, "scipy")
        constraint = np.r_[1, np.linalg.solve(k[1:, 1:], -k[1:, 0])]
        self.assertAlmostEqual(hz, np.sqrt(2) / (2 * np.pi))
        self.assertLess(residual, 1e-12)
        self.assertGreater(phi[1], 0)
        self.assertAlmostEqual(w @ phi, 1)
        self.assertAlmostEqual(w @ constraint, 0)
        self.assertGreater(abs(phi @ (m @ constraint)), 0.5)
        self.assertAlmostEqual(w @ (2j * phi + 3 * constraint), 2j)

    def test_marker_scale_and_obscured_symbol(self):
        rgb = np.full((371, 540, 3), 255, np.uint8)
        for x in np.rint(np.linspace(93, 473, 22)).astype(int):
            rgb[200:205, x - 1 : x + 2] = 0
            rgb[257:262, x - 1 : x + 2] = 0
        np.testing.assert_allclose(aero._markers(rgb), 80000j)
        rgb[200:205, 92:95] = 255
        with self.assertRaisesRegex(ValueError, "distinct"):
            aero._markers(rgb)

    @unittest.skipUnless(ARCHIVE.is_file() and find_spec("skfem"), "Optional TD-45 and scikit-fem")
    def test_local_pressure_and_cantilever(self):
        a = aero.study(ARCHIVE)
        self.assertEqual(a.coordinate.shape, (37119,))
        self.assertAlmostEqual(a.coordinate @ a.mode, 1, places=7)
        self.assertAlmostEqual(a.frequency, 593.7073, delta=0.02)
        self.assertLess(a.static_residual, 1e-7)
        self.assertLess(a.modal_residual, 1e-7)
        self.assertTrue((a.coefficients.imag > 0).all())
        self.assertAlmostEqual(a.coefficients[2], -7869 + 69933j, delta=5)
        self.assertAlmostEqual(a.coefficients[-2], -35632 + 67349j, delta=5)
