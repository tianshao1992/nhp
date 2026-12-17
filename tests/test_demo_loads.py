import unittest

import torch

from nhp.loads import HarmonicLoad


class HarmonicLoadTests(unittest.TestCase):
    def test_vector_cosine_and_scalar_sine_in_dof_order(self):
        load = HarmonicLoad((3, 1), cosine=(0.5, -0.3), sine=2.0).bind(3, 5)
        expected = torch.zeros((6, 5), dtype=torch.float64)
        expected[2, 3], expected[2, 1] = 0.5, -0.3
        expected[3, 3], expected[3, 1] = 2.0, 2.0
        expected = expected.reshape(1, -1)

        for omega in (torch.tensor(1.0), torch.tensor(20.0)):
            torch.testing.assert_close(load.get_f(omega), expected)
            torch.testing.assert_close(load.get_dfdw(omega), torch.zeros_like(expected))
            torch.testing.assert_close(load.get_d2fdw2(omega), torch.zeros_like(expected))
