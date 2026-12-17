import unittest

import torch

from nhp import Model
from nhp.loads import UnbalanceLoad
from nhp.models.blade import blade_load


class ModelInputTests(unittest.TestCase):
    def test_oscillator_and_nested_lists_share_the_same_fourier_blocks(self):
        oscillator = Model(M=2, C=0.1, K=25)
        model = Model(M=[[2]], C=[[0.1]], K=[[25]])
        self.assertEqual(model.C.item(), 0.1)
        torch.testing.assert_close(
            oscillator.harmonics(3).get_A(2.0), model.harmonics(3).get_A(2.0)
        )
        with self.assertRaisesRegex(ValueError, "same size"):
            Model(M=[[1]], C=[[0]], K=[[2, 0], [0, 3]])

    def test_unbalance_signs_and_frequency_derivatives(self):
        load = UnbalanceLoad((0, 1), cosine=(1, 1), sine=(-1, 1)).bind(Nh=3, Nf=2)
        frequency = torch.tensor(3.0, dtype=torch.float64)
        coefficients = torch.zeros((6, 2), dtype=torch.float64)
        coefficients[2] = 1
        coefficients[3, 0], coefficients[3, 1] = -1, 1
        torch.testing.assert_close(load.get_f(frequency), 9 * coefficients.reshape(1, -1))
        for value, derivative in ((load.get_f, load.get_dfdw), (load.get_dfdw, load.get_d2fdw2)):
            torch.testing.assert_close(
                torch.autograd.functional.jacobian(value, frequency), derivative(frequency)
            )

    def test_blade_travelling_wave(self):
        dofs = (0, 1, 4, 5, 8, 9, 12, 13)
        load = blade_load(dofs, blades=4, nodal_diameter=1, amplitude=10).bind(Nh=5, Nf=16)
        expected = torch.zeros((10, 16), dtype=torch.float64)
        expected[2, :2] = expected[3, 4:6] = torch.tensor([10, 1])
        expected[2, 8:10] = expected[3, 12:14] = torch.tensor([-10, -1])
        torch.testing.assert_close(load.get_f(1.0), expected.reshape(1, -1))
