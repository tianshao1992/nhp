import unittest
from unittest.mock import patch

import torch

from nhp.forces import Friction
from nhp.forces.analytic.projection import DeriveAFT
from nhp.forces.auto.projection import AutoAFT
from nhp.models.blade import BladeFriction


class SampledFrictionDerivativeTests(unittest.TestCase):
    def check_projection(self, force, coefficients, dof_count, parameters):
        nh = coefficients.numel() // (2 * dof_count)
        direction = torch.linspace(
            -0.15, 0.35, coefficients.numel(), dtype=torch.float64
        ).reshape_as(coefficients)
        for name in parameters:
            force.setfrom(name, force.getfrom(name))
        parameter = force.getfrom("n0")
        friction_coefficient = force.getfrom("mu")
        automatic = AutoAFT(nh, 61, dof_count, force)
        analytic = DeriveAFT(nh, 61, dof_count, force)
        automatic.process(coefficients)
        expected = [
            automatic.get_vector(),
            automatic.get_jacobian(),
            automatic.get_jacobian(vec2=direction),
            automatic.get_parameter_jacobian(parameter),
            automatic.get_vector((parameter, friction_coefficient)),
            *(automatic.get_vector(force.getfrom(name)) for name in parameters),
        ]
        with patch(
            "torch.autograd.grad", side_effect=AssertionError("analytic path called autograd")
        ):
            analytic.process(coefficients)
            actual = [
                analytic.get_vector(),
                analytic.get_jacobian(),
                analytic.get_jacobian(vec2=direction),
                analytic.get_parameter_jacobian(parameter),
                analytic.get_vector((parameter, friction_coefficient)),
                *(analytic.get_vector(force.getfrom(name)) for name in parameters),
            ]
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want.detach(), atol=1e-12, rtol=1e-10)
        return analytic.get_vector().reshape(nh, 2, dof_count)

    def test_coupled_normal_motion_with_open_and_closed_samples(self):
        force = Friction((0, 1), 2.1, 3.4, 0.81, 0.41)
        q = torch.tensor(
            [[0.13, 0.09, 0.0, 0.0, 0.61, -0.39, 0.08, 0.37, 0.14, 0.06, -0.06, 0.05]],
            dtype=torch.float64,
        )
        self.check_projection(force, q, 2, ("kx", "ky", "n0", "mu"))

    def test_prescribed_normal_motion(self):
        force = Friction((0,), 1.8, 0.0, 0.69, 0.42, a0=0.91)
        q = torch.tensor([[0.03, 0.0, 0.52, 0.06, 0.11, -0.075]], dtype=torch.float64)
        self.check_projection(force, q, 1, ("kx", "ky", "n0", "mu", "a0"))

    def test_assembled_four_blade_contact_on_nonconsecutive_dofs(self):
        dofs = (0, 1, 3, 4, 6, 7, 9, 10)
        force = BladeFriction(dofs, 2.14, 3.12, 0.73, 0.3, 0.45, 4)
        generator = torch.Generator().manual_seed(181)
        q = 0.21 * torch.randn(1, 6 * 12, generator=generator, dtype=torch.float64)
        result = self.check_projection(force, q, 12, ("kx", "ky", "n0", "mu"))
        xy = result[:, :, list(dofs)].reshape(3, 2, 4, 2).sum(dim=2)
        torch.testing.assert_close(xy, torch.zeros_like(xy), atol=1e-13, rtol=0)


if __name__ == "__main__":
    unittest.main()
