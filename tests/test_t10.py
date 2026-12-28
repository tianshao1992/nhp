"""T10 and T6 patch tests with analytic integration. No TD-13 data required."""

import unittest

import numpy as np

from research.sector_mesh.t10 import (
    area_t6,
    assemble_t10,
    pressure_t6,
    shape_t6,
    straight_t10,
)

MATERIAL = dict(young=210.0, poisson=0.3, density=6.0)
CELL = np.arange(10)[None]
FACES = np.array([[1, 2, 3, 5, 9, 8], [0, 3, 2, 7, 9, 6], [0, 1, 3, 4, 8, 7], [0, 2, 1, 6, 5, 4]])


def reference():
    # Unit simplex. Explicit ordering keeps the test independent of the implementation.
    return np.array(
        [
            [0.0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0.5, 0, 0],
            [0.5, 0.5, 0],
            [0, 0.5, 0],
            [0, 0, 0.5],
            [0.5, 0, 0.5],
            [0, 0.5, 0.5],
        ]
    )


class T10Tests(unittest.TestCase):
    def test_exact_mass_and_four_point_null_vector(self):
        x = reference()
        m = assemble_t10(x, CELL, **MATERIAL, mass_order=7).M.toarray()[::3, ::3]
        # ∫ λ₁^a λ₂^b λ₃^c λ₄^d dV = a!b!c!d!/(a+b+c+d+3)!.
        self.assertAlmostEqual(m.sum(), 1)
        self.assertAlmostEqual(m[0, 0], 6 / 420)
        self.assertAlmostEqual(m[4, 4], 6 * 4 / 315)
        self.assertGreater(np.linalg.eigvalsh(m)[0], 0)
        m4 = assemble_t10(x, CELL, **MATERIAL).M.toarray()[::3, ::3]
        null = np.r_[[6.0] * 4, [1.0] * 6]
        np.testing.assert_allclose(m4 @ null, 0, atol=1e-15)
        self.assertEqual(np.linalg.matrix_rank(m4), 4)
        self.assertGreater(null @ m @ null, 0.1)
        self.assertAlmostEqual(m4.sum(), 1)

    def test_rigid_body_strain_and_face_work(self):
        x = reference()
        x[4, 1] += 0.02
        k = assemble_t10(x, CELL, **MATERIAL).K.toarray()
        np.testing.assert_allclose(k, k.T, atol=2e-13)
        self.assertEqual(np.linalg.matrix_rank(k), 24)
        for axis in np.eye(3):
            np.testing.assert_allclose(k @ np.tile(axis, 10), 0, atol=2e-13)
            np.testing.assert_allclose(k @ np.cross(axis, x).ravel(), 0, atol=2e-13)
        # Uniform normal pressure = hydrostatic compression, even with a curved edge.
        p = 1.5
        u = -p * (1 - 2 * MATERIAL["poisson"]) / MATERIAL["young"] * x
        f = pressure_t6(x, FACES, p)
        np.testing.assert_allclose(k @ u.ravel(), f.ravel(), atol=2e-14)
        np.testing.assert_allclose(f.sum(0), 0, atol=1e-14)
        np.testing.assert_allclose(np.cross(x, f).sum(0), 0, atol=1e-14)
        # Uniaxial strain with free lateral contraction, standard straight tetrahedron.
        x = reference()
        k = assemble_t10(x, CELL, **MATERIAL).K
        strain = 0.01
        u = (x * [1, -0.3, -0.3] * strain).ravel()
        self.assertAlmostEqual(u @ (k @ u), MATERIAL["young"] * strain**2 / 6)

    def test_curved_volume_and_affine_mass_control(self):
        x = reference()
        # z -> z + 4h λ₀ λ₃. det J = 1 + 4h(λ₀ - λ₃), positive with unchanged volume.
        x[7, 2] += 0.1
        curved = assemble_t10(x, CELL, **MATERIAL, mass_order=7)
        affine = assemble_t10(x, CELL, **MATERIAL, mass_order="affine")
        straight = assemble_t10(straight_t10(x, CELL), CELL, **MATERIAL, mass_order=7)
        self.assertAlmostEqual(curved.M.sum() / 3, 1)
        self.assertGreater(np.linalg.norm((curved.M - affine.M).data), 0.01)
        np.testing.assert_allclose(affine.M.toarray(), straight.M.toarray(), atol=1e-13)
        np.testing.assert_allclose(affine.K.toarray(), curved.K.toarray(), atol=1e-13)
        self.assertGreater(np.linalg.norm((affine.K - straight.K).data), 1)
        self.assertAlmostEqual(x[7, 2], 0.6)

    def test_inverted_corner_and_quadrature_are_distinct(self):
        x = reference()
        x[4, 0] = 0.2
        with self.assertRaisesRegex(ValueError, "corner"):
            assemble_t10(x, CELL, **MATERIAL)
        with self.assertWarnsRegex(RuntimeWarning, "corner"):
            assemble_t10(x, CELL, **MATERIAL, strict=False)
        x[4, 0] = 0.03
        with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(ValueError, "local mass"):
            assemble_t10(x, CELL, **MATERIAL, strict=False, mass_order=7)
        x[4, 0] = -0.2
        with self.assertWarns(RuntimeWarning), self.assertRaisesRegex(ValueError, "stiffness"):
            assemble_t10(x, CELL, **MATERIAL, strict=False)
        with self.assertRaises(ValueError):
            assemble_t10(x, CELL * 0, **MATERIAL)
        with self.assertRaises(ValueError):
            assemble_t10(x, CELL, young=1, poisson=0.5, density=1)


class T6Tests(unittest.TestCase):
    def test_projection_weights_and_slopes(self):
        uv = reference()[[0, 1, 2, 4, 5, 6], :2]
        np.testing.assert_allclose(shape_t6(uv)[0], np.eye(6))
        sample = np.array([[0.17, 0.43], [0.34, 0.56]])
        n, du, dv = shape_t6(sample)
        np.testing.assert_allclose(n @ uv, sample)
        for direction, expected in zip(np.eye(2), (du, dv)):
            diff = (
                shape_t6(sample + direction * 1e-5)[0] - shape_t6(sample - direction * 1e-5)[0]
            ) / 2e-5
            np.testing.assert_allclose(diff, expected, atol=1e-10)

    def test_curved_pressure_resultant_moment_and_virtual_work(self):
        x = reference()[[0, 1, 2, 4, 5, 6]]
        faces = np.arange(6)[None, :]
        h = 0.6
        self.assertAlmostEqual(area_t6(x, faces)[0], 0.5)
        x[4, 2] = h / 4  # x(u,v)=(u,v,h u v)
        self.assertGreater(area_t6(x, faces)[0], 0.5)
        f = pressure_t6(x, faces)
        np.testing.assert_allclose(f.sum(0), [h / 6, h / 6, -0.5], atol=1e-14)
        torque = 1 / 6 + h * h / 60
        np.testing.assert_allclose(np.cross(x, f).sum(0), [-torque, torque, 0], atol=1e-14)
        p = (1 + 2j) * np.array([[1, 3, 1]])  # (1+2i)(1+2u)
        f = pressure_t6(x, faces, p)
        test = np.column_stack([x[:, 0] ** 2, np.zeros(6), x[:, 1] ** 2])
        self.assertAlmostEqual((test * f).sum(), (1 + 2j) * (h / 30 - 7 / 60))
        p6 = (1 + 2j) * (1 + 2 * x[:, 0])[None, :]
        np.testing.assert_allclose(pressure_t6(x, faces, p6, order=5), f, atol=1e-13)
        with self.assertRaises(ValueError):
            pressure_t6(x, faces, [1, 2])
        with self.assertRaises(ValueError):
            area_t6(x * 0, faces)
