import unittest

import torch

from nhp import Model


class ModelBlockTests(unittest.TestCase):
    def test_two_dof_blocks_and_frequency_derivatives(self):
        mass = torch.tensor([[2.0, 0.2], [0.2, 3.0]], dtype=torch.float64)
        damping = torch.tensor([[0.4, 0.1], [-0.2, 0.6]], dtype=torch.float64)
        stiffness = torch.tensor([[5.0, -1.0], [-1.0, 7.0]], dtype=torch.float64)
        model = Model(M=mass, C=damping, K=stiffness).harmonics(3)
        w = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)

        def block(diagonal, coupling):
            return torch.cat(
                (torch.cat((diagonal, coupling), dim=1), torch.cat((-coupling, diagonal), dim=1))
            )

        expected = torch.block_diag(
            *[block(stiffness - (h * w) ** 2 * mass, h * w * damping) for h in range(model.Nh)]
        )
        B1 = torch.block_diag(*[block(damping, 2 * h * w * mass) for h in range(model.Nh)])
        B2 = torch.block_diag(*[mass] * (2 * model.Nh))
        torch.testing.assert_close(model.get_A(w)[0], expected)
        for actual, reference in zip(model.get_B(w), (B1, B2)):
            torch.testing.assert_close(actual, reference)
        for function, derivative in (
            (model.get_A, model.get_DADw),
            (model.get_DADw, model.get_D2ADw2),
        ):
            torch.testing.assert_close(
                torch.autograd.functional.jacobian(function, w), derivative(w)
            )


if __name__ == "__main__":
    unittest.main()
