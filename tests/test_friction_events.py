import math
import unittest

import numpy as np
import torch
from scipy.integrate import quad_vec
from scipy.optimize import brentq

from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare
from nhp.forces.auto.friction import friction_intervals, project_friction
from nhp.forces.auto.projection import AutoAFT

DTYPE = torch.float64


def pairs(rows):
    return torch.tensor(rows, dtype=DTYPE)


def projection(harmonics, segments):
    """Independent quadrature of explicitly prescribed force segments."""
    orders = np.arange(1, harmonics + 1)

    def integrate(phase, force):
        angle = orders * phase
        basis = np.r_[1.0, 0.0, np.column_stack((np.cos(angle), np.sin(angle))).ravel()]
        basis[0] *= 0.5
        return force(phase) * basis / math.pi

    result = np.zeros(2 * (harmonics + 1))
    for start, stop, force in segments:
        result += quad_vec(lambda phase: integrate(phase, force), start, stop, epsabs=1e-12)[0]
    return pairs(result.reshape(-1, 2))


class FrictionEventsTests(unittest.TestCase):
    def test_matrix_free_force_and_tangent_on_open_stick_and_slip_intervals(self):
        rng = np.random.default_rng(95)
        for h, preload in [(3, -4), (5, 2.0), (11, -0.12), (69, 0.2)]:
            force = Friction((0, 1), 2.0, 1.8, preload, 0.42, integration="event")
            q = rng.normal(size=(h + 1, 2, 2)) / np.arange(1, h + 2)[:, None, None] ** 2
            q[0] = 0
            q[1, 0] = [0.67, 0.93]
            q[1, 1, 0] = -0.88
            full = prepare(force, q, None)
            action = prepare(force, q, None, matrix_free=True)
            np.testing.assert_allclose(action.force, full.force, rtol=0, atol=5e-14)
            self.assertEqual(action.jacobian.size, 0)
            v = rng.normal(size=q.shape)
            expected = full.jacobian[:, : q.size] @ v.ravel()
            np.testing.assert_allclose(action.product(v).ravel(), expected, rtol=1e-11, atol=1e-12)
            if h == 11:
                step = 1e-7
                plus, minus = [
                    prepare(force, q + s * step * v, None, matrix_free=True).force for s in [1, -1]
                ]
                np.testing.assert_allclose(
                    (plus - minus) / (2 * step), action.product(v), atol=2e-8, rtol=2e-7
                )
        with self.assertRaisesRegex(ValueError, "coupled"):
            action.product(np.ones(5))
        with self.assertRaisesRegex(ValueError, "full tangent"):
            action.directional(v)

    def test_variable_load_slip_releases_at_bound_extrema(self):
        displacement = pairs([[0.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
        normal = pairs([[1.0, 0.0], [0.5, 0.0], [0.0, 0.0]])
        kt, mu = displacement.new_tensor(1.0), displacement.new_tensor(1.0)
        traction, reaction = project_friction(displacement, normal, kt, mu)
        intervals = friction_intervals(displacement, normal, kt, mu)

        radius = math.sqrt(17.0) / 2.0
        phase = math.atan(0.25)
        onset = math.asin(2.0 / radius - 1.0)
        first, second = phase + onset, math.pi / 2.0 + phase
        third, fourth = math.pi - phase + onset, 3.0 * math.pi / 2.0 - phase
        self.assertEqual(
            [interval.mode for interval in intervals],
            ["stick", "positive_slip", "stick", "negative_slip", "stick"],
        )
        stops = [interval.stop for interval in intervals]
        np.testing.assert_allclose(
            stops, [first, second, third, fourth, math.tau], rtol=0.0, atol=2e-12
        )
        np.testing.assert_allclose(
            [interval.start for interval in intervals], [0.0, *stops[:-1]], rtol=0.0, atol=2e-12
        )

        def forward_stick(t):
            return 2.0 * math.sin(t) - (1.0 - radius)

        def reverse_stick(t):
            return 2.0 * math.sin(t) - (radius - 1.0)

        def capacity(t):
            return 1.0 + 0.5 * math.cos(t)

        expected = projection(
            2,
            [
                (0.0, first, forward_stick),
                (first, second, capacity),
                (second, third, reverse_stick),
                (third, fourth, lambda t: -capacity(t)),
                (fourth, math.tau, forward_stick),
            ],
        )
        torch.testing.assert_close(traction, expected, atol=2e-12, rtol=2e-12)
        torch.testing.assert_close(reaction, normal, atol=2e-12, rtol=2e-12)
        self.assertAlmostEqual(2.0 * math.pi * traction[1, 0].item(), 3.996434118809714, places=10)

    def test_high_stiffness_contact_between_every_uniform_sample(self):
        center, half_width = 0.17, 0.004
        left, right = center - half_width, center + half_width
        kn, kt, mu = 2.4e8, 40.0, 0.3
        displacement = pairs([[0.0, 0.0], [0.0, 1.0]])
        normal = pairs(
            [[-kn * math.cos(half_width), 0.0], [kn * math.cos(center), kn * math.sin(center)]]
        )
        kt, mu = displacement.new_tensor(kt), displacement.new_tensor(mu)
        uniform = np.arange(64) * math.tau / 64.0
        self.assertTrue(np.all(np.cos(uniform - center) < math.cos(half_width)))
        traction, reaction = project_friction(displacement, normal, kt, mu)
        intervals = friction_intervals(displacement, normal, kt, mu)
        self.assertEqual(
            [interval.mode for interval in intervals], ["open", "stick", "positive_slip", "open"]
        )

        def force_n(t):
            offset = t - center
            return (
                2.0
                * kn
                * math.sin((half_width + offset) / 2.0)
                * math.sin((half_width - offset) / 2.0)
            )

        def stretch(t):
            return kt.item() * 2.0 * math.cos((t + left) / 2.0) * math.sin((t - left) / 2.0)

        slip = brentq(lambda t: stretch(t) - mu.item() * force_n(t), center, right, xtol=5e-15)
        np.testing.assert_allclose(
            [interval.stop for interval in intervals],
            [left, slip, right, math.tau],
            rtol=0.0,
            atol=3e-12,
        )
        expected_n = projection(1, [(left, right, force_n)])
        expected_t = projection(
            1, [(left, slip, stretch), (slip, right, lambda t: mu.item() * force_n(t))]
        )
        torch.testing.assert_close(reaction, expected_n, atol=5e-8, rtol=5e-8)
        torch.testing.assert_close(traction, expected_t, atol=5e-8, rtol=5e-8)
        self.assertGreater(traction[0, 0].item(), 0.0)

    def test_flat_turning_point_still_releases_slip(self):
        # Changing the phase origin must only rotate the force coefficients.
        for center in (2.0, 0.0, 0.1946146146146146, 0.5372072072072073, 6.2):
            with self.subTest(center=center):
                self._check_flat_reversal(center)

    def _check_flat_reversal(self, center):
        # x = (1 - cos(phase - center))**3 has a fifth-order root of x'.
        cap = 0.01
        amplitudes = (-3.75, 1.5, -0.25)
        displacement = pairs(
            [
                [2.5, 0.0],
                *[
                    [amplitude * math.cos(order * center), amplitude * math.sin(order * center)]
                    for order, amplitude in enumerate(amplitudes, 1)
                ],
            ]
        )
        normal = torch.zeros_like(displacement)
        normal[0, 0] = cap

        def x(phase):
            return (1.0 - math.cos(phase - center)) ** 3

        first_slip = center + math.acos(1.0 - (2.0 * cap) ** (1.0 / 3.0))
        second_slip = center + math.tau - math.acos(1.0 - (8.0 - 2.0 * cap) ** (1.0 / 3.0))
        expected = projection(
            3,
            [
                (center, first_slip, lambda phase: x(phase) - cap),
                (first_slip, center + math.pi, lambda _: cap),
                (center + math.pi, second_slip, lambda phase: x(phase) - 8.0 + cap),
                (second_slip, center + math.tau, lambda _: -cap),
            ],
        )
        traction, _ = project_friction(displacement, normal, 1.0, 1.0)
        torch.testing.assert_close(traction, expected, atol=1e-11, rtol=1e-10)
        law = Friction((0, 1), 1.0, 1.0, cap, 1.0, integration="event")
        q = torch.stack((displacement, torch.zeros_like(displacement)), dim=-1)
        manual = prepare(law, q.numpy(), 128).force.reshape(4, 2, 2)[:, :, 0]
        np.testing.assert_allclose(manual, expected.numpy(), atol=1e-11, rtol=1e-10)

    def test_recontact_phase_contributes_to_the_normal_preload_gradient(self):
        displacement = pairs([[0.0, 0.0], [0.0, 1.0]])
        preload, kt, mu = 0.2, displacement.new_tensor(3.0), displacement.new_tensor(2.0)

        def forces(eta):
            normal = torch.stack(
                (eta, eta.new_zeros(()), eta.new_ones(()), eta.new_zeros(()))
            ).reshape(2, 2)
            return project_friction(displacement, normal, kt, mu)

        parameter = displacement.new_tensor(preload)
        traction_derivative, reaction_derivative = torch.autograd.functional.jacobian(
            forces, parameter
        )
        right = math.acos(-preload)
        left = -right
        slip = brentq(
            lambda t: kt.item() * (math.sin(t) - math.sin(left))
            - mu.item() * (preload + math.cos(t)),
            -math.pi / 2.0,
            right,
        )
        entry_derivative = -kt.item() * preload / math.sqrt(1.0 - preload**2)
        expected_t = projection(
            1, [(left, slip, lambda _: entry_derivative), (slip, right, lambda _: mu.item())]
        )
        expected_n = projection(1, [(left, right, lambda _: 1.0)])
        torch.testing.assert_close(traction_derivative, expected_t, atol=2e-11, rtol=2e-11)
        torch.testing.assert_close(reaction_derivative, expected_n, atol=2e-11, rtol=2e-11)

    def test_full_stick_differentiates_selected_periodic_offset(self):
        displacement = pairs([[0.4, 0.0], [0.2, 0.15]])
        normal = pairs([[2.0, 0.0], [0.3, -0.1]])
        kt, mu = displacement.new_tensor(2.0), displacement.new_tensor(0.5)

        def force(direction):
            return project_friction(
                displacement + direction * displacement_change,
                normal + direction * normal_change,
                kt,
                mu,
            )[0]

        def analytic_force(direction):
            x = displacement + direction * displacement_change
            n = normal + direction * normal_change
            lower = kt * x[1] - mu * n[1]
            upper = kt * x[1] + mu * n[1]
            traction_dc = (torch.linalg.vector_norm(upper) - torch.linalg.vector_norm(lower)) / 2.0
            return torch.stack((torch.stack((traction_dc, traction_dc.new_zeros(()))), kt * x[1]))

        displacement_change = pairs([[0.3, 0.0], [0.1, -0.7]])
        normal_change = pairs([[0.1, 0.0], [-0.3, 0.4]])
        origin = displacement.new_zeros(())
        self.assertEqual(
            [part.mode for part in friction_intervals(displacement, normal, kt, mu)], ["stick"]
        )
        torch.testing.assert_close(force(origin), analytic_force(origin), atol=2e-12, rtol=2e-12)
        calculated = torch.autograd.functional.jacobian(force, origin)
        expected = torch.autograd.functional.jacobian(analytic_force, origin)
        torch.testing.assert_close(calculated, expected, atol=2e-11, rtol=2e-11)

    def test_second_derivative_through_a_window_crossing_phase_zero(self):
        displacement = pairs([[0.08, 0.0], [0.43, -0.81], [0.13, 0.19]])
        normal = pairs([[0.28, 0.0], [0.7, 0.17], [0.15, -0.11]])
        direction = pairs([[0.1, 0.0], [0.5, -1.0], [0.7, 0.5]])

        def derivative(value):
            offset = torch.tensor(value, dtype=DTYPE, requires_grad=True)
            traction, _ = project_friction(displacement + offset * direction, normal, 1.5, 0.32)
            (first,) = torch.autograd.grad(traction[2, 1], offset, create_graph=True)
            return first, offset

        first, offset = derivative(0.0)
        (curvature,) = torch.autograd.grad(first, offset)
        step = 1e-5
        reference = (derivative(step)[0] - derivative(-step)[0]) / (2.0 * step)
        torch.testing.assert_close(curvature, reference, atol=1e-8, rtol=1e-7)

    def test_aft_places_event_force_and_subtracts_the_normal_preload(self):
        kt, kn, preload, mu = 1.0, 2.0, 1.0, 1.0
        dofs = (2, 0)
        force = Friction(dofs, kt, kn, preload, mu, integration="event")
        aft = AutoAFT(2, 16, 3, force)
        displacement = pairs([[0.0, 0.0], [0.0, 2.0]])
        normal_displacement = pairs([[0.0, 0.0], [0.25, 0.0]])
        x = torch.zeros((2, 2, 3), dtype=DTYPE)
        x[..., dofs[0]] = displacement
        x[..., dofs[1]] = normal_displacement
        aft.process(x.reshape(1, -1))

        normal = kn * normal_displacement
        normal[0, 0] += preload
        shear, reaction = project_friction(displacement, normal, x.new_tensor(kt), x.new_tensor(mu))
        expected = torch.zeros_like(x)
        expected[..., dofs[0]] = shear
        expected[..., dofs[1]] = reaction
        expected[0, 0, dofs[1]] -= preload
        torch.testing.assert_close(
            aft.get_vector(), expected.reshape(1, -1), atol=2e-12, rtol=2e-12
        )

    def test_aft_projects_prescribed_normal_load_onto_the_tangential_dof(self):
        kt, preload, amplitude, mu = 3.0, 0.25, 1.0, 0.5
        force = Friction((1,), kt, 0.0, preload, mu, a0=amplitude, integration="event")
        aft = AutoAFT(2, 16, 2, force)
        x = torch.zeros((2, 2, 2), dtype=DTYPE)
        x[..., 1] = pairs([[0.0, 0.0], [1.0, 0.0]])
        aft.process(x.reshape(1, -1))

        normal = pairs([[preload, 0.0], [0.0, amplitude]])
        shear, _ = project_friction(x[..., 1], normal, x.new_tensor(kt), x.new_tensor(mu))
        expected = torch.zeros_like(x)
        expected[..., 1] = shear
        torch.testing.assert_close(
            aft.get_vector(), expected.reshape(1, -1), atol=2e-12, rtol=2e-12
        )


if __name__ == "__main__":
    unittest.main()
