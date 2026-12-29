"""Independent force, closure and tangent checks for the sampled two-tangent law."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from math import tau
from unittest.mock import patch

import numpy as np

from nhp.forces.jenkins import ClosureError, Law
from nhp.forces.jenkins import project as reference
from nhp.forces.jenkins_tangent import (
    TangentError,
    preload_derivative,
    project,
    project_and_tangent,
    tangent,
)
from nhp.harmonic.jenkins import pairs, phasors
from papers.geometry import MESH
from papers.shroud import sectors, surface


def mixed():
    """Strict stick, one/two active disks, rotating slip, detachment and two multi-arc paths."""
    q = np.zeros((7, 3, 7))
    q[1, 1, :2], q[1, 2, 2] = [1, 0.2], 0.1
    q[2, 1, 0], q[2, 2, 1] = 1, 0.6
    q[3, 1, 1] = q[3, 2, 2] = 1.2
    q[4, 0, 0] = -2
    q[5:] = np.random.default_rng(1024).normal(size=(2, 3, 7)) * 0.21
    q[5, 0] = [-0.7, 0, 0, 1.2, 0, 0, 0]
    q[6, 0] = [-1, 0.3, 0.1, 0.9, 0.2, 0.5, 0.05]
    return q, Law(2, 3, 1, 1, samples=32)


def central(q, law, step=1e-6):
    """One perturbation per coefficient, in parallel across independent points."""
    jac = []
    for column in np.eye(q[0].size):
        d = step * column.reshape(q.shape[1:])
        diff = reference(q + d, law)[0] - reference(q - d, law)[0]
        jac.append(diff.reshape(len(q), -1) / (2 * step))
    return np.stack(jac, axis=2)


class JenkinsTangentTests(unittest.TestCase):
    def check_blocks(self, q, law):
        original = q.copy()
        *outputs, jac = project_and_tangent(q, law)
        for actual, force_only, old in zip(outputs, project(q, law), reference(q, law)):
            np.testing.assert_allclose(actual, old, atol=2e-12, rtol=0)
            np.testing.assert_allclose(force_only, old, atol=2e-12, rtol=0)
        np.testing.assert_array_equal(q, original)
        np.testing.assert_allclose(jac, central(q, law), atol=2e-8, rtol=0)
        plus = reference(q, replace(law, preload=law.preload + 1e-6))[0]
        minus = reference(q, replace(law, preload=law.preload - 1e-6))[0]
        np.testing.assert_allclose(
            preload_derivative(jac), (plus - minus) / 2e-6, atol=2e-8, rtol=0
        )
        return jac

    def test_static_active_disks_lift_off_and_wraparound(self):
        q, law = mixed()
        jac = self.check_blocks(q, law)
        np.testing.assert_array_equal(jac[0], np.eye(21))
        np.testing.assert_array_equal(jac[4], 0)
        # 两个约束的交点横坐标为 sqrt(P² − 0.6²)，一个约束时为 P。
        np.testing.assert_allclose(preload_derivative(jac)[1:3, 1, 0], [1, 1.25])
        self.assertEqual(preload_derivative(jac)[4, 0, 0], -1)
        self.check_blocks(q[:2, :, :1] * 2, law)

    def test_frictionless_and_first_harmonic(self):
        q, law = mixed()
        jac = self.check_blocks(q[5:], replace(law, mu=0))
        np.testing.assert_array_equal(jac[:, 7:], 0)
        q = np.array([[[0, 1.1, 0.7], [0.15, 1.4, -0.7], [0, 0.1, 0.6]]])
        self.check_blocks(q, law)

    def test_circle_against_exact_discrete_phase_and_its_derivative(self):
        # Sampled rotating slip has T = R exp(i(θ+φ)), R = 1.
        rho = 1.2
        q = np.zeros((1, 3, 3))
        q[0, 1, 1] = q[0, 2, 2] = rho
        for m in (16, 128):
            law = Law(1, 1, 1, 1, m)
            f, opened, slipped, defect, jac = project_and_tangent(q, law)
            self.assertTrue(slipped[0] and not opened[0])
            self.assertLess(defect[0], 1e-10)
            x = np.cos(np.pi / m) / rho
            phi = np.arccos(x) - np.pi / m
            dphi = x / (rho * np.sqrt(1 - x * x))
            a, b = np.cos(phi), np.sin(phi)
            np.testing.assert_allclose(f[0, 1:, 1:], [[a, -b], [b, a]], atol=1e-10, rtol=0)
            df = (jac[0, :, 4] + jac[0, :, 8]).reshape(3, 3)
            exact = dphi * np.array([[-b, -a], [a, -b]])
            np.testing.assert_allclose(df[1:, 1:], exact, atol=1e-10, rtol=0)
            # Freeze the converged initial offset when perturbing rho. The new orbit fails closure.
            theta = np.arange(m) * tau / m
            unit = np.stack([np.cos(theta), np.sin(theta)])
            offset = ((f[0, 1:, 1:] - rho * np.eye(2)) @ unit[:, -1])[None]

            def frozen(amplitude):
                shear, _, _ = law.cycle((amplitude * unit)[None], np.ones((1, m)), offset)
                return (2 / m) * shear[0] @ unit.T

            frozen_df = (frozen(rho + 1e-6) - frozen(rho - 1e-6)) / 2e-6
            self.assertGreater(np.max(abs(frozen_df - exact)), 0.35)

    def test_scaled_circles_close_on_the_disk_and_keep_the_radial_derivative(self):
        q = np.zeros((1, 3, 3))
        q[0, 1, 1] = q[0, 2, 2] = 2
        for m in (4, 32):
            x = np.cos(np.pi / m) / 2
            phi = np.arccos(x) - np.pi / m
            a, b = np.cos(phi), np.sin(phi)
            exact = x * np.array([[-b, -a], [a, -b]]) / (2 * np.sqrt(1 - x * x))
            for s in (1.0, 2e-10, 5e-11, 1e-12, 1e-40):
                with self.subTest(m=m, scale=s):
                    law = Law(s, s, 2 * s, 0.5, m)
                    for evaluate in (reference, project, project_and_tangent):
                        f, opened, slipped, defect, *blocks = evaluate(q * s, law)
                        self.assertTrue(slipped[0] and not opened[0])
                        self.assertLess(defect[0] / s, 2e-10)
                        np.testing.assert_allclose(
                            f[0, 1:] / s, [[0, a, -b], [0, b, a]], atol=2e-10, rtol=0
                        )
                        if blocks:
                            jac = blocks[0][0]
                            df = (jac[:, 4] + jac[:, 8]).reshape(3, 3)
                            np.testing.assert_allclose(df[1:, 1:], exact, atol=2e-10, rtol=0)

    def test_scaling_is_local_and_grazing_stays_ambiguous(self):
        # Both points in the same call. Unit normal load must not hide tiny shear.
        for s in (1e-12, 1e-32):
            law = Law(1, 1, 0, 0.5, 16)
            q = np.zeros((2, 3, 3))
            q[:, 0, 0] = [2, 2 * s]
            q[:, 1, 1] = q[:, 2, 2] = [2, 2 * s]
            f, _, slip, _, blocks = project_and_tangent(q, law)
            self.assertTrue(slip.all())
            np.testing.assert_allclose(f[1] / s, f[0], atol=1e-12)
            np.testing.assert_allclose(blocks[1], blocks[0], atol=1e-12)
            tiny_radius = replace(law, mu=0.5 * s)
            q[1, 0, 0] = 2
            ft, _, slip, _, bt = project_and_tangent(q[1:], tiny_radius)
            self.assertTrue(slip[0])
            np.testing.assert_allclose(ft[0, 1:] / s, f[0, 1:], atol=1e-12)
            np.testing.assert_allclose(bt[0, 3:, 3:], blocks[0, 3:, 3:], atol=1e-12)
            q[1, 0, :2] = [s, s]
            with self.assertRaises(TangentError):
                tangent(q, law)

    def test_open_windows_and_shifted_stick_survive_a_change_of_units(self):
        q, law = mixed()
        for trial in (q, np.array([[[0.0, 1.1, 0.7], [0.15, 1.4, -0.7], [0.0, 0.1, 0.6]]])):
            expected = project_and_tangent(trial, law)
            s = 1e-12
            small = replace(law, preload=law.preload * s)
            for evaluate in (reference, project, project_and_tangent):
                f, opened, slip, defect, *jac = evaluate(trial * s, small)
                np.testing.assert_allclose(f / s, expected[0], atol=5e-10, rtol=0)
                np.testing.assert_allclose(opened, expected[1], atol=1e-12)
                np.testing.assert_array_equal(slip, expected[2])
                self.assertLess(max(defect / s), 2e-10)
                if jac:
                    np.testing.assert_allclose(jac[0], expected[-1], atol=2e-9, rtol=0)

    def test_bias_does_not_erase_sliding_or_a_recontact_reset(self):
        a, b = (np.sqrt(7) + 1) / 4, (np.sqrt(7) - 1) / 4
        r = np.sqrt(2)
        expected = np.array(
            [[[0, a, -b], [0, b, a]], [[3 * r / 16, (5 - r) / 8, (1 - r) / 8], [0, 0, 0]]]
        )
        for s, d in ((1.0, 0.0), (2.0**-40, 1.0), (1.0, 2.0**54)):
            law = Law(1, 1, 2 * s, 0.5, 4)
            q = np.zeros((2, 3, 3))
            q[:, 1, 0] = d
            q[:, 1, 1] = q[0, 2, 2] = 2 * s
            q[1, 0, :2] = [-2 * s, 2 * s]
            for evaluate in (reference, project, project_and_tangent):
                f, opened, slip, gap, *jac = evaluate(q, law)
                np.testing.assert_allclose(f[:, 1:] / s, expected, atol=2e-12, rtol=0)
                np.testing.assert_allclose(opened, [0, 0.5])
                self.assertTrue(slip.all())
                self.assertLess(max(gap / s), 2e-10)
                if jac:
                    np.testing.assert_allclose(jac[0][:, 3:, [3, 6]], 0.0, atol=2e-13)

    def test_large_target_preserves_stick_and_two_disk_projection(self):
        # Unit disk and unit disks at (0, ±.6). The joint target is far to the right.
        d = 2.0**54
        q = np.zeros((3, 3, 3))
        q[:, 1, 0] = [d, d, 0.25]
        q[0, 1, 1] = 0.25
        q[1, 2, 1] = 0.6
        law = Law(1, 1, 1.0, 1.0, 16)
        f, _, slip, _, jac = project_and_tangent(q, law)
        np.testing.assert_array_equal(slip, False)
        np.testing.assert_allclose(f[:, 1, 0], [0.75, 0.8, 0.25], atol=2e-14, rtol=0)
        np.testing.assert_allclose(f, reference(q, law)[0], atol=2e-14, rtol=0)
        np.testing.assert_allclose(jac[:, 3, 0], [1, 1.25, 0], atol=2e-14)
        np.testing.assert_allclose(jac[:, 3, 3], [0, 0, 1], atol=2e-14)
        self.assertAlmostEqual(jac[0, 6, 6] * d, 1.0)

    def test_normal_windows_do_not_square_the_force_scale(self):
        # N/s = 1/2 + cos(theta). Two zeros at 2π/3 and 4π/3.
        law = Law(1, 1, 0.0, 0.0, 16)
        for w in (3, 5):
            q = np.zeros((3, 3, w))
            scale = np.array([1.0, 1e-180, 1e155])
            q[:, 0, :2] = scale[:, None] * [0.5, 1.0]
            with np.errstate(over="raise"):
                for evaluate in (reference, project, project_and_tangent):
                    f, opened, _, _, *jac = evaluate(q, law)
                    np.testing.assert_allclose(opened, 1 / 3, atol=1e-13, rtol=0)
                    for i in (1, 2):
                        np.testing.assert_allclose(f[i] / scale[i], f[0], atol=1e-13, rtol=0)
                        if jac:
                            np.testing.assert_allclose(jac[0][i], jac[0][0], atol=1e-13, rtol=0)

    def test_rotation_covariance_and_single_window_batches(self):
        q, law = mixed()
        turn = np.array([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])
        rotate = np.kron(turn, np.eye(q.shape[-1]))
        expected = rotate @ tangent(q, law) @ rotate.T

        def singles(n, *args):
            return [slice(i, i + 1) for i in range(n)]

        with patch("nhp.forces.jenkins_tangent._batches", singles):
            actual = tangent(turn @ q, law)
        np.testing.assert_allclose(actual, expected, atol=2e-9, rtol=0)

    def test_central_difference_crossing_the_stick_limit(self):
        # F_t,dc = min(q_t,dc, P − 0.2) here. A secant across the kink has the wrong slope.
        q = np.zeros((1, 3, 3))
        q[0, 1, :2] = [0.80000035, 0.2]
        law = Law(1, 1, 1, 1)
        self.assertAlmostEqual(tangent(q, law)[0, 3, 3], 0)
        self.assertAlmostEqual(central(q, law, 1e-6)[0, 3, 3], 0.325)
        self.assertAlmostEqual(central(q, law, 1e-7)[0, 3, 3], 0)

    def test_switch_grazing_and_repeated_active_disks_need_explicit_fallback(self):
        q = np.zeros((4, 3, 7))
        q[1, 0, 3] = 1
        q[2, 1, 1] = 1
        q[3, 1, [0, 5]] = [1.3, 0.2]
        law = Law(1, 1, 1, 1, 24)
        with self.assertRaisesRegex(TangentError, r"\[1, 2, 3\]"):
            tangent(q, law)
        with self.assertWarnsRegex(RuntimeWarning, r"\[1, 2, 3\]"):
            jac = tangent(q, law, fallback=1e-6)
        np.testing.assert_array_equal(jac[0], np.eye(21))
        np.testing.assert_allclose(jac[1:], central(q[1:], law), atol=1e-12)
        # Special exact-stick H=1 quadrature changes under transverse perturbation.
        q = np.array([[[-1, 1, 0], [0, 0.5, 0], [0, 0, 0]]])
        with self.assertRaises(TangentError):
            tangent(q, law)

    def test_invalid_arguments_unsupported_mode_and_failed_closure(self):
        q, law = mixed()
        for step in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                tangent(q, law, fallback=step)
        with self.assertRaises(ValueError):
            tangent(q[:, :, :-1], law)
        with self.assertRaises(ValueError):
            preload_derivative(np.empty((2, 6, 6)))
        with self.assertRaises(TangentError):
            tangent(q[:1], replace(law, method="chord"))
        with patch("nhp.forces.jenkins_tangent._periodic", side_effect=ClosureError):
            with self.assertRaises(ClosureError):
                tangent(q, law, fallback=1e-6)

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_false_stick_hides_preload_sensitivity_of_work(self):
        frames, area, face = sectors(1)
        maps = [frames[h % 2].direct(tau * 2800 * h) for h in range(4)]
        law = Law(0.22, 0.1, 4.92, 0.3, samples=128)
        orbit = surface(face, area, 0).solve(maps, law)
        q = pairs(orbit.displacement.reshape(4, -1)) * np.array([0.22, 0.1, 0.1])[:, None]
        for m, expected in [(64, 0), (128, -0.983)]:
            dp = preload_derivative(tangent(q, replace(law, samples=m)))
            product = (
                phasors(dp * area[:, None, None])[:, :, 1:] * orbit.displacement[:, :, 1:].conj()
            )
            slope = np.pi * np.arange(4) @ product.imag.sum(axis=(1, 2))
            self.assertAlmostEqual(slope, expected, delta=0.001)  # µJ/N at fixed displacement

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_eo4_finite_difference_crosses_a_discrete_slip_event(self):
        frames, area, face = sectors(1)
        maps = [frames[h % 2].direct(tau * 2800 * h) for h in range(8)]
        law = Law(0.22, 0.1, 0.08, 0.3, samples=128)
        orbit = surface(face, area, 0).solve(maps, law)
        q = pairs(orbit.displacement.reshape(8, -1)) * np.array([0.22, 0.1, 0.1])[:, None]
        # Normal sin(3θ) -> axial cos(θ). Keep the converged orbit fixed.
        exact = tangent(q, law)[:, 31, 6]
        for step in (1e-6, 1e-7):
            d = np.zeros_like(q)
            d[:, 0, 6] = step
            df = (reference(q + d, law)[0] - reference(q - d, law)[0]) / (2 * step)
            error = np.max(abs(df[:, 2, 1] - exact))
            if step == 1e-6:
                self.assertGreater(error, 1e-3)
            else:
                self.assertLess(error, 2e-7)
