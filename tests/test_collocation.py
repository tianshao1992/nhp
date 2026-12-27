"""HDHB checks in physical sample coordinates and independent Fourier references."""

import unittest

import torch

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver, UnbalanceLoad
from nhp.forces import CoupledCubic, Cubic, Force, Friction, Gap
from nhp.harmonic import TimeCollocation
from nhp.models.blade import BladeFriction


class CollocationTests(unittest.TestCase):
    def test_warm_start_at_new_frequency_uses_fixed_balance(self):
        model = Model(M=1, C=0.4, K=40)
        p = TimeCollocation(model, HarmonicLoad(0, sine=1), harmonics=2)
        solver = NewtonSolver(p, max_err=1e-12)
        seed = solver.solve_w_X(6.21)
        before = seed.clone()
        w = 6.32
        result = solver.solve_w_X(w, X0=seed)
        q = p.to_fourier(result)
        expected = 1 / abs(40 - w**2 + 0.4j * w)
        self.assertAlmostEqual(q[:, 2:4].norm().item(), expected, places=12)
        self.assertTrue(torch.equal(seed, before))
        self.assertTrue(solver.last_info.converged)
        self.assertLess(solver.last_info.residual_norm, 1e-12)

    def test_two_dof_linear_response_and_phase_derivatives(self):
        model = Model(M=[[2, 0], [0, 1]], C=[[0.1, 0.03], [-0.03, 0.2]], K=[[7, -1], [-1, 3]])
        load = HarmonicLoad((0, 1), dc=(1, 2), cosine=(0.4, 0), sine=(0, -0.3))
        p = TimeCollocation(model, load, harmonics=4)
        w = 1.3
        X = NewtonSolver(p).solve_w_X(w)
        z = model.K - w**2 * model.M + 1j * w * model.C
        amplitude = torch.linalg.solve(z, z.new_tensor([0.4, 0.3j]))
        static = torch.linalg.solve(model.K, model.K.new_tensor([1, 2]))
        expected = static + (torch.exp(1j * p.phase[:, None]) * amplitude).real
        self.assertEqual(X.shape, (1, 18))
        torch.testing.assert_close(p.history(X), expected, rtol=1e-12, atol=1e-12)
        # The highest resolvable harmonic checks the odd-grid differentiation convention.
        torch.testing.assert_close(p.D @ (4 * p.phase).cos(), -4 * (4 * p.phase).sin())
        torch.testing.assert_close(p.D2 @ (4 * p.phase).sin(), -16 * (4 * p.phase).sin())

    def test_cubic_agrees_with_minimal_grid_aft(self):
        model = Model(M=1, C=0.15, K=4)
        load = HarmonicLoad(0, cosine=0.5, dc=0.02)
        cubic = Cubic(0, k=3)
        p = TimeCollocation(model, load, cubic, harmonics=4)
        hb = HarmonicBalance(
            model, load, cubic, HBConfig(harmonics=4, samples=p.Nt, derivatives="ad")
        )
        solver = NewtonSolver(p, max_err=1e-12)
        X = solver.solve_w_X(1.2)
        q = NewtonSolver(hb, max_err=1e-12).solve_w_X(1.2)
        self.assertGreater(solver.last_info.iterations, 0)
        torch.testing.assert_close(p.to_fourier(X), q, rtol=1e-9, atol=1e-11)
        solver.solve_w_X(1.2, p.history(X))
        self.assertEqual(solver.last_info.iterations, 0)

    def test_newton_treats_parameters_as_fixed(self):
        def parameter(value):
            return torch.tensor(value, dtype=torch.float64, requires_grad=True)

        model = Model(M=1, C=0.15, K=parameter(4.0))
        load = HarmonicLoad(0, cosine=parameter(0.5))
        p = TimeCollocation(model, load, Cubic(0, k=parameter(3.0)))
        x = NewtonSolver(p, max_err=1e-12).solve_w_X(1.2)
        r, j = p.equilibrium(x, p.scalar(1.2), True)
        self.assertFalse(r.requires_grad or j.requires_grad)
        self.assertLess(r.abs().max().item(), 1e-12)

    def test_unresolved_third_harmonic_aliases_to_dc_on_three_nodes(self):
        p = TimeCollocation(
            Model(M=0, C=0, K=1), HarmonicLoad(0, cosine=1), Cubic(0, k=1), harmonics=1
        )
        x = p.phase.cos()[None, :]
        residual, _ = p.equilibrium(x, p.scalar(1), False)
        # cos³(θ) = 3 cos(θ)/4 + cos(3θ)/4. At the three nodes cos(3θ) = 1.
        torch.testing.assert_close(p.to_fourier(residual), x.new_tensor([[0.25, 0, 0.75, 0]]))

    def test_active_dof_scatter_and_time_derivatives(self):
        class RateForce(Force):
            DOF = (1,)

            def get_f(self, x, dx, d2x):
                return dx + 0.3 * d2x

        eye = torch.eye(3, dtype=torch.float64)
        model = Model(M=eye, C=0.1 * eye, K=2 * eye)
        for fn in (RateForce(), CoupledCubic((2, 0), [3, 4])):
            p = TimeCollocation(model, HarmonicLoad(0), fn, harmonics=2)
            w = p.scalar(1.7)
            x = torch.stack((p.phase.cos(), p.phase.sin(), (2 * p.phase).cos()), dim=1)
            q = p.coefficients(x)
            residual, tangent = p.equilibrium(q, w, True)
            if isinstance(fn, RateForce):
                nonlinear = residual - (p.matrix(w) @ q.unsqueeze(-1)).squeeze(-1)
                expected = torch.zeros_like(x)
                expected[:, 1] = w * p.phase.cos() - 0.3 * w**2 * p.phase.sin()
                torch.testing.assert_close(nonlinear.reshape_as(x), expected)
            direction = torch.cos(0.3 * torch.arange(p.size, dtype=q.dtype))[None, :]
            step = 1e-6
            plus, _ = p.equilibrium(q + step * direction, w, False)
            minus, _ = p.equilibrium(q - step * direction, w, False)
            torch.testing.assert_close(
                (tangent @ direction.T).squeeze(-1),
                (plus - minus) / (2 * step),
                rtol=1e-7,
                atol=1e-8,
            )

    def test_reject_unsupported_inputs(self):
        class OtherModel(Model):
            pass

        model = Model(M=1, C=0, K=1)
        load = HarmonicLoad(0)
        with self.assertRaises(TypeError):
            TimeCollocation(OtherModel(M=1, C=0, K=1), load)
        with self.assertRaises(TypeError):
            TimeCollocation(model, UnbalanceLoad(0))
        with self.assertRaisesRegex(TypeError, "get_f"):
            TimeCollocation(model, load, Force())
        for order in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                TimeCollocation(model, load, harmonics=order)
        with self.assertRaises(ValueError):
            TimeCollocation(model, load, Cubic((0, 0), k=1))
        with self.assertRaises(MemoryError):
            TimeCollocation(Model(M=1, C=0, K=1, max_matrix_bytes=8), load)

    def test_reject_history_dependent_and_event_forces(self):
        eye = torch.eye(4, dtype=torch.float64)
        model = Model(M=eye, C=0.1 * eye, K=2 * eye)
        for force in (
            Gap(0, 0, 2, integration="event"),
            Friction((0, 1), 2, 1, 0.2, 0.3),
            Friction(0, 2, 1, 0.2, 0.3, a0=0.1),
            BladeFriction((0, 1, 2, 3), 2, 1, 0.2, 0.3, af=0, Nb=2),
        ):
            with self.subTest(force=force), self.assertRaisesRegex(ValueError, "memoryless"):
                TimeCollocation(model, HarmonicLoad(0), force)
