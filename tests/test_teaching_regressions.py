import importlib
import math
import unittest
from pathlib import Path

import torch

from nhp import (
    ArcLengthSolver,
    HarmonicBalance,
    HarmonicLoad,
    HBConfig,
    Model,
    NewtonSolver,
    SolverError,
)
from nhp.analysis.stability import StabilitySolver
from nhp.forces import Cubic, Force, Friction, Gap, Rub
from nhp.forces.auto.gap import contact_intervals, project_gap
from nhp.forces.auto.projection import AutoAFT
from nhp.models.rotor import RotorModel

DTYPE = torch.float64


def setUpModule():
    torch.set_num_threads(1)


class StaticParameter(Force):
    DOF = (0,)
    parameters = ("p",)
    p = 0.0

    def get_f(self, x, dx, d2x):
        return 0 * x + self.p


def static_problem(force):
    return HarmonicBalance(
        Model(M=1, C=0.4, K=1), HarmonicLoad((0,), dc=1), force, HBConfig(harmonics=0, samples=32)
    )


def gap_problem(stiffness):
    return HarmonicBalance(
        Model(M=1, C=0.4, K=40),
        HarmonicLoad((0,), sine=100),
        Gap((0,), g=10, k=stiffness),
        HBConfig(harmonics=4, samples=1024),
    )


def balance(problem, w, q):
    problem.aft.process(q)
    linear = (problem.linear.get_A(w) @ q.unsqueeze(-1)).squeeze(-1)
    return (linear + problem.aft.get_vector() - problem.fl.get_f(w)).detach()


class TeachingRegressions(unittest.TestCase):
    def test_demos_import_from_project_root(self):
        directory = Path(__file__).resolve().parents[1] / "demo"
        for example in sorted(directory.glob("*.py")):
            with self.subTest(example=example.name):
                importlib.import_module(f"demo.{example.stem}")

    def test_aft_jacobian_on_first_evaluation(self):
        aft = AutoAFT(3, 64, 1, Cubic((0,), 2.0))
        q = torch.tensor([[0.2, 0.0, 0.8, 0.3, -0.2, 0.1]], dtype=DTYPE)
        direction = torch.tensor([[0.05, 0.0, 0.4, -0.1, 0.2, 0.3]], dtype=DTYPE)
        aft.process(q)
        product = (aft.get_jacobian().detach() @ direction.unsqueeze(-1)).squeeze(-1)
        step = 1e-6
        aft.process(q + step * direction)
        plus = aft.get_vector().detach()
        aft.process(q - step * direction)
        minus = aft.get_vector().detach()
        torch.testing.assert_close(product, (plus - minus) / (2 * step), atol=1e-8, rtol=1e-8)
        self.assertFalse(q.requires_grad)

    def test_newton_rejects_an_unbalanced_iterate(self):
        problem = static_problem(Cubic((0,), 1.0))
        short = NewtonSolver(problem, max_iter=1)
        with self.assertRaises(SolverError) as caught:
            short.solve_w_X(1.0)
        self.assertFalse(caught.exception.info.converged)
        self.assertGreater(caught.exception.info.scaled_residual, 0.1)

        solver = NewtonSolver(problem)
        q = solver.solve_w_X(1.0)
        self.assertTrue(solver.last_info.converged)
        self.assertAlmostEqual(q[0, 0].item(), 0.6823278038, places=7)

    def test_parameter_corrector_uses_the_returned_parameter(self):
        problem = static_problem(StaticParameter())
        q0 = NewtonSolver(problem).solve_w_X(1.0)
        arc = ArcLengthSolver(problem, arc_len=0.2)
        p, q = arc.solve_p_X(1.0, 0.0, q0, "p")
        problem.fn.setfrom("p", p)
        self.assertLess(balance(problem, 1.0, q).abs().max().item(), 1e-10)
        self.assertAlmostEqual(p.item(), 0.2 / math.sqrt(2), places=9)
        self.assertLess(arc.last_info.constraint_error, 1e-10)

    def test_previous_point_orients_the_weighted_frequency_corrector(self):
        problem = static_problem(Cubic((0,), 0.0))
        q = NewtonSolver(problem).solve_w_X(2.0)
        arc = ArcLengthSolver(problem, arc_len=0.6, weight_w=2.0)
        w, displacement = arc.solve_w_X(2.0, q, previous=(2.1, q))
        self.assertAlmostEqual(w.item(), 1.88)
        self.assertAlmostEqual(arc.last_info.step, 0.24)
        torch.testing.assert_close(displacement, q)
        with self.assertRaisesRegex(ValueError, "distinct"):
            arc.solve_w_X(2.0, q, previous=(2.0, q))

    def test_peak_condition_selects_the_requested_harmonic_and_dof(self):
        mass = torch.eye(2, dtype=DTYPE)
        stiffness = torch.diag(torch.tensor([40.0, 70.0], dtype=DTYPE))
        model = Model(M=mass, C=0.4 * mass, K=stiffness)

        class TwoHarmonicLoad(HarmonicLoad):
            def get_f(self, w):
                coefficients = super().get_f(w)
                coefficients.reshape(self.Nh, 2, self.Nf)[2, 1, 1] = 20.0
                return coefficients

        excitation = TwoHarmonicLoad((0, 1), sine=(10.0, 20.0))
        expected_frequency = math.sqrt(70.0 - 0.4**2 / 2)
        for method in ("ad", "analytic"):
            for harmonic in (1, 2):
                force = Cubic((0, 1), 0.0)
                config = HBConfig(harmonics=2, samples=32, derivatives=method)
                problem = HarmonicBalance(model, excitation, force, config)
                newton = NewtonSolver(problem, max_err=1e-11)
                with self.subTest(derivatives=method, harmonic=harmonic):
                    frequency, q = newton.solve_w_p_X(
                        math.sqrt(70.0) / harmonic, 0.0, "k", DOF=1, harmonic=harmonic
                    )
                    self.assertAlmostEqual(
                        frequency.item(), expected_frequency / harmonic, places=9
                    )
                    curvature = newton.peak_curvature(
                        frequency, 0.0, q, "k", DOF=1, harmonic=harmonic
                    )
                    self.assertLess(curvature.item(), 0)

    def test_stiff_gap_warm_start(self):
        problem = gap_problem(10)
        solver = NewtonSolver(problem, max_iter=40, max_err=1e-9)
        q = None
        for stiffness in torch.logspace(1, 7, 28, dtype=DTYPE):
            problem.fn.k = stiffness.item()
            q = solver.solve_w_X(6.3, X0=q)
        self.assertLess(balance(problem, 6.3, q).abs().max().item(), 1e-7)
        self.assertGreater(problem.aft.f_time.max().item(), 1e4)

    def test_gap_frequency_corrector_crosses_first_contact(self):
        problem = gap_problem(1e7)
        solver = NewtonSolver(problem)
        w0, w1 = 5.2 * math.tau, 5.1 * math.tau
        q0, q1 = solver.solve_w_X(w0), solver.solve_w_X(w1)
        ds = math.sqrt((w1 - w0) ** 2 + (q1 - q0).square().sum().item())
        arc = ArcLengthSolver(problem, arc_len=ds, direction=-1)
        w, q = arc.solve_w_X(w0, q0)
        self.assertLess(w.item(), w0)
        for _ in range(70):
            if problem.aft.f_time.max().item() > 0:
                break
            w, q = arc.solve_w_X(w, q)
        self.assertGreater(problem.aft.f_time.max().item(), 0)
        self.assertLess(balance(problem, w, q).abs().max().item(), 1e-7)
        self.assertLess(arc.last_info.constraint_error, 1e-10)

    def test_gap_event_projection_resolves_contact_between_samples(self):
        sample_count = 64
        half_width = 0.004
        phase = math.pi / sample_count
        stiffness = 2.4e8
        gap = math.cos(half_width)
        q = torch.tensor([[0.0, 0.0, math.cos(phase), math.sin(phase)]], dtype=DTYPE)
        sampled = AutoAFT(2, sample_count, 1, Gap((0,), gap, stiffness))
        event = AutoAFT(2, sample_count, 1, Gap((0,), gap, stiffness, integration="event"))
        sampled.process(q)
        event.process(q)
        self.assertEqual(sampled.get_vector().abs().max().item(), 0.0)
        mean = stiffness / math.pi * (math.sin(half_width) - half_width * math.cos(half_width))
        self.assertAlmostEqual(event.get_vector()[0, 0].item(), mean, places=7)
        expected = stiffness * half_width / math.pi
        self.assertAlmostEqual(event.get_jacobian()[0, 0, 0].item() / expected, 1.0, places=8)
        pairs = q.reshape(-1, 2)
        interval = torch.tensor([[phase - half_width, phase + half_width]], dtype=DTYPE)
        torch.testing.assert_close(contact_intervals(pairs, gap=gap), interval)
        torch.testing.assert_close(
            project_gap(pairs, stiffness, gap=gap).reshape_as(q), event.get_vector()
        )

    def test_gap_event_hessian_at_period_boundary(self):
        # sin(phase) - sin(2*phase)/4 crosses zero at both 0 and pi.
        pairs = torch.tensor(
            [[0.0, 0.0], [0.0, 1.0], [0.0, -0.25]], dtype=DTYPE, requires_grad=True
        )
        gap = torch.zeros((), dtype=DTYPE, requires_grad=True)
        mean = project_gap(pairs, 1.0, gap=gap)[0, 0]
        (derivative,) = torch.autograd.grad(mean, gap, create_graph=True)
        (curvature,) = torch.autograd.grad(derivative, gap)
        self.assertAlmostEqual(derivative.item(), -0.5, places=12)
        self.assertAlmostEqual(curvature.item(), (1 / 0.5 + 1 / 1.5) / math.tau, places=12)

    def test_event_peak_ad_row_matches_the_stationarity_residual(self):
        model = Model(M=1, C=0.4, K=40)
        outer = HarmonicLoad((0,), sine=100)
        q = torch.tensor([[0.2, 0.0, 12.0, 0.8, -0.4, 0.3, 0.2, 0.11]], dtype=DTYPE)
        w = torch.tensor([7.1], dtype=DTYPE)
        direction = torch.tensor(
            [[0.2, 0.0, -0.3, 0.1, 0.1, -0.2, -0.4, 0.1, 0.3, 4.0]], dtype=DTYPE
        )
        cases = [
            (Gap((0,), 10.0, 80.0, integration="event"), "k", 80.0),
            (Friction((0,), 30.0, 0.0, 240.0, 0.3, a0=0.0, integration="event"), "n0", 240.0),
        ]
        for force, name, value in cases:
            with self.subTest(force=type(force).__name__):
                problem = HarmonicBalance(model, outer, force, HBConfig(harmonics=3, samples=64))
                state = torch.cat((q, w[:, None], q.new_tensor([[value]])), dim=1)

                def evaluate(z, jacobian):
                    return problem.peak_equilibrium(
                        z[:, :-2], z[:, -2], (name, z[:, -1]), 0, jacobian, vary_parameter=True
                    )

                _, jacobian = evaluate(state, True)
                step = 1e-5
                plus = evaluate(state + step * direction, False)[0]
                minus = evaluate(state - step * direction, False)[0]
                derivative = (jacobian @ direction.unsqueeze(-1)).squeeze(-1)
                torch.testing.assert_close(
                    derivative, (plus - minus) / (2 * step), atol=1e-6, rtol=2e-6
                )

    def test_peak_recomputes_frequency_dependent_load(self):
        class FrequencyLoad:
            direction = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=DTYPE)

            def get_f(self, w):
                return w**2 * self.direction

            def get_dfdw(self, w):
                return 2 * w * self.direction

        problem = HarmonicBalance(
            Model(M=1, C=0.4, K=4),
            FrequencyLoad(),
            Cubic((0,), 0.0),
            HBConfig(harmonics=1, samples=64),
        )
        solver = NewtonSolver(problem)
        w, q = solver.solve_w_p_X(2.0, 0.0, "k")
        self.assertAlmostEqual(w.item(), math.sqrt(2 * 4.0**2 / (2 * 4.0 - 0.4**2)), places=7)
        self.assertLess(balance(problem, w, q).abs().max().item(), 1e-8)

    def test_friction_history_closes_with_separation(self):
        phase = math.tau * torch.arange(64, dtype=DTYPE) / 64
        x = phase.cos()
        y = 0.15 + 0.32 * phase.cos() + 0.6 * phase.sin()
        force = Friction((0, 1), 3.0, 1.0, 0.0, 0.45)
        u = torch.stack((x, y)).requires_grad_()
        shear, normal = force.get_f(u, u, u)
        limit = 0.45 * normal
        old_shear = shear.roll(1) + 3.0 * (x - x.roll(1))
        torch.testing.assert_close(
            shear, old_shear.clamp(min=-limit, max=limit), atol=1e-12, rtol=1e-12
        )
        self.assertTrue(shear[normal == 0].eq(0).all())
        self.assertTrue(torch.isfinite(torch.autograd.grad(shear.sum(), u)[0]).all())

    def test_rotor_frequency_derivatives_and_origin(self):
        identity = torch.eye(2, dtype=DTYPE)
        rotor = RotorModel(
            identity,
            0.2 * identity,
            0.1 * identity,
            40 * identity,
            0.3 * identity,
            0.02 * identity,
        ).harmonics(3)
        w, step = 6.0, 1e-5
        for function, derivative in (
            (rotor.get_A, rotor.get_DADw),
            (rotor.get_DADw, rotor.get_D2ADw2),
            (lambda w: rotor.get_B(w)[0], rotor.get_DBDw),
        ):
            difference = (function(w + step) - function(w - step)) / (2 * step)
            torch.testing.assert_close(difference, derivative(w), atol=5e-9, rtol=1e-9)

        force = Rub((0, 1), 1e-4, 1e7, 0.1)
        x = torch.zeros((2, 4), dtype=DTYPE, requires_grad=True)
        f = force.get_f(x, x, x)
        self.assertTrue(f.eq(0).all())
        self.assertTrue(torch.autograd.grad(f.sum(), x)[0].eq(0).all())

    def test_hill_keeps_both_linear_modes(self):
        mass = torch.eye(2, dtype=DTYPE)
        damping = torch.diag(torch.tensor([0.2, -0.2], dtype=DTYPE))
        stiffness = torch.diag(torch.tensor([1.0, 6.25], dtype=DTYPE))
        problem = HarmonicBalance(
            Model(M=mass, C=damping, K=stiffness),
            HarmonicLoad((0,)),
            Cubic((0, 1), 0.0),
            HBConfig(harmonics=2, samples=64),
        )
        solver = StabilitySolver(problem)
        exponents, _ = solver.solve(4.0, torch.zeros((1, 12), dtype=DTYPE))
        self.assertEqual(len(exponents), 4)
        self.assertAlmostEqual(float(exponents[:, 0].max()), 0.1, places=8)

    def test_hill_rejects_a_friction_history(self):
        force = Friction((0,), 1.0, 0.0, 1.0, 0.3, a0=0.0)
        problem = HarmonicBalance(
            Model(M=1, C=0.4, K=1), HarmonicLoad((0,)), force, HBConfig(harmonics=1, samples=32)
        )
        solver = StabilitySolver(problem)
        with self.assertRaises(NotImplementedError):
            solver.solve(2.0, torch.zeros((1, 4), dtype=DTYPE))


if __name__ == "__main__":
    unittest.main()
