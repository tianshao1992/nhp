import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from nhp.forces import CoupledCubic, DoubleGap, Rub
from nhp.forces.analytic.projection import DeriveAFT
from nhp.forces.auto.projection import AutoAFT

DTYPE = torch.float64


class SampledForceDerivativeTests(unittest.TestCase):
    def check_derivatives(self, force, parameters):
        # Noncontiguous, reversed active DOFs check projection and global assembly.
        pairs = torch.tensor(
            [
                [[0.17, 0.8, -0.12], [0.0, 0.0, 0.0]],
                [[0.62, -0.6, 0.91], [-0.73, 0.1, 0.28]],
                [[0.07, 0.01, -0.15], [0.11, -0.02, 0.19]],
            ],
            dtype=DTYPE,
        )
        q = pairs.reshape(1, -1)
        direction = torch.cos(0.32 * torch.arange(q.numel(), dtype=DTYPE)).reshape_as(q)
        other_force = deepcopy(force)
        for name in parameters:
            for law in (force, other_force):
                law.setfrom(name, law.getfrom(name))

        reference = AutoAFT(3, 64, 3, other_force)
        analytic = DeriveAFT(3, 64, 3, force)
        reference.process(q)
        force_vector = reference.get_vector()
        jacobian = reference.get_jacobian()
        directional = reference.get_jacobian(vec2=direction)
        with patch(
            "torch.autograd.grad", side_effect=AssertionError("analytic kernel used autograd")
        ):
            analytic.process(q)
            torch.testing.assert_close(analytic.get_vector(), force_vector, atol=2e-12, rtol=2e-11)
            torch.testing.assert_close(analytic.get_jacobian(), jacobian, atol=2e-12, rtol=2e-11)
            torch.testing.assert_close(
                analytic.get_jacobian(vec2=direction), directional, atol=2e-12, rtol=2e-11
            )

        for name in parameters:
            with self.subTest(parameter=name):
                parameter = other_force.getfrom(name)
                force_p = reference.get_vector(parameter)
                jacobian_p = reference.get_parameter_jacobian(parameter)
                force_pp = reference.get_vector([parameter, parameter])
                change = 0.23
                augmented = torch.cat(
                    (
                        directional + change * jacobian_p,
                        jacobian_p @ direction.unsqueeze(-1) + change * force_pp.unsqueeze(-1),
                    ),
                    dim=-1,
                )
                with patch(
                    "torch.autograd.grad",
                    side_effect=AssertionError("analytic kernel used autograd"),
                ):
                    torch.testing.assert_close(
                        analytic.get_vector(name), force_p, atol=2e-12, rtol=2e-11
                    )
                    torch.testing.assert_close(
                        analytic.get_parameter_jacobian(name), jacobian_p, atol=2e-12, rtol=2e-11
                    )
                    torch.testing.assert_close(
                        analytic.get_vector([name, name]), force_pp, atol=2e-12, rtol=2e-11
                    )
                    torch.testing.assert_close(
                        analytic.get_directional_jacobian(direction, name, change),
                        augmented,
                        atol=2e-12,
                        rtol=2e-11,
                    )

    def test_double_gap(self):
        self.check_derivatives(DoubleGap((2, 0), 0.41, 4.7), ("k", "g"))
        gaps = torch.tensor([[0.42], [0.37]], dtype=DTYPE)
        self.check_derivatives(DoubleGap((2, 0), gaps, 4.7), ("k",))

    def test_rub_with_separation(self):
        self.check_derivatives(Rub((2, 0), 0.65, 4.3, 0.32), ("k", "g", "miu"))

    def test_coupled_cubic(self):
        self.check_derivatives(CoupledCubic((2, 0), [-4.5, -3.2]), ())
        self.check_derivatives(CoupledCubic((2, 0), -4.5), ("k",))

    def test_zero_slope_at_contact_threshold(self):
        cases = (
            (DoubleGap((0, 1), 0.25, 8.0), [0.25, -0.25]),
            (Rub((0, 1), 0.0, 8.0, 0.3), [0.0, 0.0]),
        )
        for force, dc in cases:
            with self.subTest(force=type(force).__name__):
                q = torch.tensor([[*dc, 0.0, 0.0]], dtype=DTYPE)
                analytic = DeriveAFT(1, 16, 2, force)
                reference = AutoAFT(1, 16, 2, force)
                analytic.process(q)
                reference.process(q)
                torch.testing.assert_close(
                    analytic.get_vector(), reference.get_vector(), atol=0.0, rtol=0.0
                )
                torch.testing.assert_close(
                    analytic.get_jacobian(), reference.get_jacobian(), atol=0.0, rtol=0.0
                )
                self.assertTrue(analytic.get_jacobian().eq(0).all())


if __name__ == "__main__":
    unittest.main()
