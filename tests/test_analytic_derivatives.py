import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from nhp import HarmonicBalance, HBConfig, Model
from nhp.forces import Cubic, DoubleGap, Friction, Gap
from nhp.forces.analytic.projection import DeriveAFT
from nhp.forces.auto.projection import AutoAFT
from nhp.local import NewtonSolver

DTYPE = torch.float64


class AnalyticDerivativeTests(unittest.TestCase):
    def check_derivatives(self, force, coefficients, nf, parameters):
        q = torch.tensor([coefficients], dtype=DTYPE)
        nh = q.numel() // (2 * nf)
        reference_force = deepcopy(force)
        analytic = DeriveAFT(nh, 64, nf, force)
        reference = AutoAFT(nh, 64, nf, reference_force)
        direction = torch.cos(0.71 * torch.arange(q.numel(), dtype=DTYPE)).reshape_as(q)
        h = 2e-6

        analytic.process(q)
        reference.process(q)
        f, jacobian = analytic.get_vector(), analytic.get_jacobian()
        hessian_direction = analytic.get_jacobian(vec2=direction)
        torch.testing.assert_close(f, reference.get_vector(), atol=2e-9, rtol=2e-8)
        torch.testing.assert_close(jacobian, reference.get_jacobian(), atol=2e-9, rtol=2e-8)
        torch.testing.assert_close(
            hessian_direction, reference.get_jacobian(vec2=direction), atol=2e-9, rtol=2e-8
        )

        def evaluate(state):
            reference.process(state)
            return reference.get_vector().detach(), reference.get_jacobian().detach()

        fp, jp = evaluate(q + h * direction)
        fm, jm = evaluate(q - h * direction)
        tangent = (jacobian @ direction.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(tangent, (fp - fm) / (2 * h), atol=2e-7, rtol=2e-7)
        torch.testing.assert_close(hessian_direction, (jp - jm) / (2 * h), atol=3e-7, rtol=3e-7)

        for name in parameters:
            with self.subTest(parameter=name):
                original = force.getfrom(name)
                value = float(original)
                force.setfrom(name, q.new_tensor(value))
                reference_force.setfrom(name, q.new_tensor(value))
                p = force.getfrom(name)
                p_ref = reference_force.getfrom(name)
                analytic.process(q)
                reference.process(q)
                parameter_force = analytic.get_vector(p)
                parameter_jacobian = analytic.get_parameter_jacobian(p)
                p_force_ref = reference.get_vector(p_ref)
                torch.testing.assert_close(parameter_force, p_force_ref, atol=2e-9, rtol=2e-8)
                torch.testing.assert_close(
                    parameter_jacobian,
                    reference.get_jacobian(vec1=p_force_ref),
                    atol=2e-9,
                    rtol=2e-8,
                )
                torch.testing.assert_close(
                    analytic.get_vector([p, p]),
                    reference.get_vector([p_ref, p_ref]),
                    atol=2e-9,
                    rtol=2e-8,
                )

                setattr(reference_force, name, value + h)
                fp, jp = evaluate(q)
                setattr(reference_force, name, value - h)
                fm, jm = evaluate(q)
                torch.testing.assert_close(
                    parameter_force, (fp - fm) / (2 * h), atol=2e-7, rtol=2e-7
                )
                torch.testing.assert_close(
                    parameter_jacobian, (jp - jm) / (2 * h), atol=2e-7, rtol=2e-7
                )
                setattr(force, name, original)
                setattr(reference_force, name, original)

    def test_first_harmonic_cap_and_complement(self):
        for law in (Gap, DoubleGap):
            for k in (-2.1, 2.1):
                with self.subTest(law=law, k=k):
                    self.check_derivatives(
                        law([0], 0.4, k, integration="event"),
                        [0.45, 0.0, 0.9, -0.52],
                        1,
                        ("k", "g"),
                    )

    def test_cubic(self):
        self.check_derivatives(Cubic((0,), 2.8), [0.2, 0.0, 0.8, 0.3, -0.2, 0.1], 1, ("k",))

    def test_gap_crosses_regular_contact_boundaries(self):
        force = Gap((0,), 0.4, 6.7, integration="event")
        self.check_derivatives(force, [0.15, 0.0, 1.31, 0.3, 0.1, -0.06], 1, ("g", "k"))

    def test_double_gap_crosses_both_stops_with_nonzero_mean(self):
        force = DoubleGap((0,), 0.4, 6.7, integration="event")
        self.check_derivatives(force, [0.15, 0.0, 1.31, 0.3, 0.1, -0.06], 1, ("g", "k"))

    def test_coupled_friction_separates_and_recontacts(self):
        force = Friction((0, 1), 1.5, 1.1, 0.28, 0.32, integration="event")
        q = [0.08, 0.0, 0.0, 0.0, 0.43, 0.7, -0.81, 0.17, 0.13, 0.15, 0.19, -0.11]
        self.check_derivatives(force, q, 2, ("kx", "ky", "n0", "mu"))

    def test_friction_with_prescribed_variable_normal_load(self):
        force = Friction((0,), 2.8, 0.0, 0.36, 0.6, a0=1.2, integration="event")
        self.check_derivatives(
            force, [0.05, 0.0, 0.2, -0.75, 0.11, 0.18], 1, ("kx", "n0", "mu", "a0")
        )

    def test_coincident_extrema_have_independent_boundary_curvatures(self):
        force = Friction((0, 1), 2.0, 1.0, 3.0, 0.5, integration="event")
        aft = DeriveAFT(2, 64, 2, force)
        q = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.3, 0.4, 0.0, 0.0]], dtype=DTYPE)
        direction = torch.zeros_like(q)
        direction[0, 7] = 1.0
        # The full-stick DC offset is half the difference of the norms of
        # (.8, .5*y_sin) and (.4, -.5*y_sin). Their extrema coincide at
        # y_sin=0, but the phases move at different rates.
        expected = 0.5 * 0.5**2 * (1 / 0.8 - 1 / 0.4)
        aft.process(q)
        curvature = aft.get_jacobian(vec2=direction)[0, 0, 7]
        self.assertAlmostEqual(curvature.item(), expected, places=10)
        reference = AutoAFT(2, 64, 2, force)
        reference.process(q)
        self.assertAlmostEqual(
            reference.get_jacobian(vec2=direction)[0, 0, 7].item(), expected, places=10
        )
        h = 2e-6
        aft.process(q + h * direction)
        plus = aft.get_jacobian()[0, 0, 7].item()
        aft.process(q - h * direction)
        minus = aft.get_jacobian()[0, 0, 7].item()
        self.assertAlmostEqual((plus - minus) / (2 * h), expected, places=8)

    def test_newton_balance_and_peak_without_autograd(self):
        class FrequencyLoad:
            direction = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=DTYPE)
            curvature_calls = 0

            def get_f(self, w):
                return w.square() * self.direction

            def get_dfdw(self, w):
                return 2.0 * w * self.direction

            def get_d2fdw2(self, w):
                self.curvature_calls += 1
                return 2.0 * self.direction

        identity = torch.ones((1, 1), dtype=DTYPE)
        force, outer = Cubic((0,), 0.05), FrequencyLoad()
        model = Model(M=identity, C=0.4 * identity, K=4.0 * identity)
        problem = HarmonicBalance(model, outer, force, HBConfig(1, 64, "analytic"))
        solver = NewtonSolver(problem, max_iter=30, max_err=1e-12)
        forbid = AssertionError("the analytic solver called reverse-mode autograd")
        with patch("torch.autograd.grad", side_effect=forbid):
            q = solver.solve_w_X(1.8)
            self.assertTrue(solver.last_info.converged)
            w, peak = solver.solve_w_p_X(2.0, 0.05, "k", X0=q)
            self.assertTrue(solver.last_info.converged)
            self.assertGreater(outer.curvature_calls, 0)

            parameter = ("k", peak.new_tensor([0.05]))
            residual, _ = solver.balance.peak_equilibrium(
                peak, w, parameter, 0, False, vary_parameter=False
            )
            self.assertLess(residual.abs().max().item(), 1e-8)
            h = 1e-4
            left = solver.solve_w_X(w - h, X0=peak)
            right = solver.solve_w_X(w + h, X0=peak)
            _, response_ww = solver.solve2(w, 0.05, peak, None, ["w", "w"])
            torch.testing.assert_close(
                response_ww, (right - 2 * peak + left) / h**2, atol=2e-3, rtol=1e-5
            )
            amplitude = torch.linalg.vector_norm(peak[:, 2:]).item()
            self.assertGreater(amplitude, torch.linalg.vector_norm(left[:, 2:]).item())
            self.assertGreater(amplitude, torch.linalg.vector_norm(right[:, 2:]).item())


if __name__ == "__main__":
    unittest.main()
