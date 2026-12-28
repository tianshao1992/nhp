"""TD-45 pressure direction, thin-edge aliasing and optional local data regression."""

import unittest

import numpy as np

from research.full_annulus import td45
from research.mistuning import pressure, rotor67


def thin_blade():
    xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]], float) + [
        2.0,
        3.0,
    ]
    bottom = np.column_stack([xy, np.zeros(8)])
    top = bottom + [0.0, 0.0, 0.01]
    x = np.vstack([bottom, top])
    cells = np.array([[0, 1, 2, 3, 8, 9, 10, 11]])  # pressure extraction needs corners only
    panels = np.array([[0, 3, 2, 1, 7, 6, 5, 4], [8, 9, 10, 11, 12, 13, 14, 15]])
    pressures = np.repeat([[3.0, -1.0], [1.0, 2.0]], 8, axis=0)
    return x, cells, panels, np.column_stack([x, pressures])


class PressureMapTest(unittest.TestCase):
    def test_opposite_sides_and_moment(self):
        x, cells, panels, samples = thin_blade()
        expected = 4 * ((3 - 1j) - (1 + 2j))
        f = pressure.mapped_force(x, cells, panels, samples)
        force, moment = pressure.resultants(x, f)
        np.testing.assert_allclose(force, [0, 0, expected], atol=1e-12)
        np.testing.assert_allclose(moment, [3 * expected, -2 * expected, 0], atol=1e-12)
        unchecked, _ = rotor67.pressure(x, panels, samples, order=9)
        self.assertLess(abs(pressure.resultants(x, unchecked)[0][2]), 0.2 * abs(expected))

    def test_reject_inward_and_ambiguous(self):
        x, cells, panels, _ = thin_blade()
        panels[0] = np.arange(8)
        with self.assertRaisesRegex(ValueError, "Inward"):
            pressure.sides(x, cells, panels)
        d = np.array([[0, 0.001], [0.001, 0], [0.00001, 0.00002]])
        np.testing.assert_array_equal(pressure.labels_from_distance(d, 5e-5), [0, 1, -1])

    def test_projection_inside_and_outside(self):
        x, _, panels, _ = thin_blade()
        points = np.array([[2.0, 3.0, 0.2], [4.0, 3.0, 0.0], [4.0, 5.0, 0.0]])
        distance = pressure.distance(points, x[panels[:1]])
        np.testing.assert_allclose(distance, [0.2, 1.0, np.sqrt(2)], atol=1e-12)

    def test_phasor_sign(self):
        # TD-45 rotates Re/Im by +2 sector pitches. NHP expands exp(-i e theta).
        p = 2 - 3j
        theta = np.arange(td45.SECTORS) * td45.PITCH
        c, s = np.cos(2 * theta), np.sin(2 * theta)
        ring = (c * p.real - s * p.imag) + 1j * (s * p.real + c * p.imag)
        coefficients = np.fft.ifft(ring)
        self.assertEqual(np.argmax(abs(coefficients)), td45.SECTORS - 2)
        np.testing.assert_allclose(coefficients[-2], p)

    @unittest.skipUnless(td45.DEFAULT.is_file(), "Optional ANSYS TD-45 archive not cached")
    def test_cfx_skins(self):
        x, cells, _, _, panels, samples, _, _ = rotor67.inputs()
        labels, d = pressure.partition(x, cells, panels, samples)
        np.testing.assert_array_equal(np.bincount(labels), [1140, 1140])
        self.assertEqual(np.count_nonzero(abs(d[:, 0] - d[:, 1]) <= 5e-5), 1093)
        f = pressure.mapping(x, panels, samples, labels, d, "shared", 9)
        force, moment = pressure.resultants(x, f)
        self.assertAlmostEqual(force[2], 1.407346 - 1.271706j, places=5)
        self.assertAlmostEqual(moment[0], 0.250239 - 0.335898j, places=5)
