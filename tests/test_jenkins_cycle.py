"""Exact stick/slip half-cycle, failed shortcuts and EO4 nodal feedback."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import cos, pi, sin
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm
from scipy.optimize import root

from nhp.analysis.jenkins_cycle import Cycle, SwitchError, Variation
from nhp.forces.jenkins import Law
from papers.geometry import MESH

study = import_module("papers.2018_instability_boundary.jenkins_modes")


def exact_case():
    """x starts at its maximum. Determine that maximum, forcing phase and slip entry."""
    k, d, kt, r, f = 0.5, 0.08, 1.0, 0.4, 0.4

    def segment(dt, stiffness, bias):
        # x,v,cos,-sin,1. Constant bias c in stick or saturated traction −R in slip.
        generator = np.array(
            [
                [0, 1, 0, 0, 0],
                [-stiffness, -d, f, 0, -bias],
                [0, 0, 0, 1, 0],
                [0, 0, -1, 0, 0],
                [0, 0, 0, 0, 0.0],
            ]
        )
        return expm(generator * dt)

    def condition(z):
        a, b, t = z
        start = np.array([a, 0, cos(b), -sin(b), 1.0])
        entry = segment(t, k + kt, r - kt * a) @ start
        end = segment(pi - t, k, -r) @ entry
        return np.array([entry[0] - a + 2 * r / kt, end[0] + a, end[1]])

    fit = root(condition, [1.0, 1.9, 1.3], tol=1e-12)
    np.testing.assert_allclose(fit.fun, 0, atol=1e-11)
    a, b, t = fit.x
    # Shift the Poincaré section to the interior of the sticking interval.
    shift = t / 2
    start = np.array([a, 0, cos(b), -sin(b), 1.0])
    c = r - kt * a
    state = segment(shift, k + kt, c) @ start
    y0 = np.r_[state[:2], c, 0.0]
    model = Cycle([k], [d], [[[0], [1], [0]]], [f], [1.0], Law(1.0, kt, r, 1.0), phase=b + shift)
    stick = np.array([[0, 1, 0], [-k - kt, -d, -1], [0, 0, 0.0]])
    slip = np.array([[0, 1, 0], [-k, -d, 0], [0, -kt, 0.0]])
    projection = np.array([[1, 0, 0], [0, 1, 0], [-kt, 0, 0.0]])
    half = expm(stick * shift) @ expm(slip * (pi - t)) @ projection @ expm(stick * (t - shift))
    exact = np.zeros((4, 4))
    exact[:3, :3] = half @ half
    exact[3, 3] = np.exp(-4 * (kt * a - r) / r)
    return model, y0, shift, exact


class CycleTests(unittest.TestCase):
    def test_entry_projection_corrects_a_false_instability(self):
        model, initial, shift, exact = exact_case()
        y = initial.copy()
        run = model.run(y)
        np.testing.assert_array_equal(y, initial)
        np.testing.assert_allclose(
            [t for t, _, _ in run.events],
            [shift, pi - shift, pi + shift, 2 * pi - shift],
            atol=1e-10,
            rtol=0,
        )
        self.assertEqual([e for _, _, e in run.events], [True, False, True, False])
        np.testing.assert_allclose(run.period, exact, atol=1e-10, rtol=0)
        self.assertLess(run.error, 1e-10)
        self.assertAlmostEqual(run.radius, 0.2085790749, places=8)
        with patch.object(model, "entry", lambda *args: None):
            wrong = model.run(initial)
        self.assertLess(wrong.error, 1e-10)
        self.assertAlmostEqual(wrong.radius, 2.0627328611, places=8)

    def test_nonlinear_differences_and_offset_shooting(self):
        model, y, _, exact = exact_case()
        initial = y + [0.002, -0.001, 0.004, -0.003]
        with self.assertRaisesRegex(SwitchError, "did not close"):
            model.shoot(initial, limit=0)
        solved = model.shoot(initial, rtol=1e-11, tol=1e-10)
        np.testing.assert_allclose(solved.initial, y, atol=1e-9, rtol=0)
        step = 1e-5
        for j, d in enumerate(step * np.eye(len(y))):
            plus = model.run(y + d, tangent=False, rtol=1e-12)
            minus = model.run(y - d, tangent=False, rtol=1e-12)
            np.testing.assert_allclose(
                (plus.end - minus.end) / (2 * step), exact[:, j], atol=2e-8, rtol=0
            )
        with self.assertRaises(ValueError):
            _ = plus.radius

    def test_newmark_no_switch_schedule(self):
        model, y, _, _ = exact_case()
        errors = [np.max(abs(study.newmark(model, y, n) - y)) for n in (128, 512, 2048)]
        self.assertLess(errors[-1], errors[0] / 20)
        self.assertLess(errors[-1], 1e-5)

    def test_free_memory_and_nonpositive_pressure_are_rejected(self):
        model, _, _, _ = exact_case()
        stationary = Cycle([1], [0.1], [[[0], [1], [0]]], [0], [1], model.law)
        self.assertAlmostEqual(stationary.run(np.zeros(4)).radius, 1.0)
        with self.assertRaisesRegex(SwitchError, "Free memory"):
            stationary.shoot(np.zeros(4))
        with self.assertRaisesRegex(SwitchError, "strictly inside"):
            stationary.run([0, 0, 0.4, 0.0])
        normal = Cycle([1], [0.1], [[[1], [0], [0]]], [0], [1], model.law)
        with self.assertRaisesRegex(SwitchError, "Loss of contact"):
            normal.run([0, -1.0, 0, 0])

    def test_invalid_controls_and_data(self):
        model, initial, _, _ = exact_case()
        for options in [{"rtol": 0.0}, {"steps": 3}, {"samples": -1}]:
            with self.assertRaises(ValueError):
                model.run(initial, **options)
        for y in [initial[:-1], initial.astype(complex), np.full(4, np.nan)]:
            with self.assertRaises(ValueError):
                model.run(y)
        for b in [np.ones((2, 3, 1)), np.ones((1, 3, 1), complex)]:
            with self.assertRaises(ValueError):
                Cycle([1], [0.1], b, [0], [1], model.law)

    def test_complex_modal_phase_preserves_virtual_work_and_entry(self):
        b = np.array([[[0.2], [1.0], [0.1]]])
        law = Law(0.22, 0.1, 3.0, 0.3)
        real = Variation([1.0], [0.01], b, [2.0], law)
        phase = np.exp(0.7j)
        complex_mode = Variation([1.0], [0.01], phase * b, [2.0], law)
        transform = np.diag([phase, phase, 1.0, 1.0])
        expected = transform.conj().T @ real.linear @ transform
        np.testing.assert_allclose(complex_mode.linear, expected, atol=1e-14)
        u = np.array([0.6, 0.8])
        data = []
        for model in [real, complex_mode]:
            flow = np.eye(4, dtype=model.linear.dtype)
            model.entry(flow, 0, u)
            change = model.linear @ flow
            model.slide(
                change,
                flow,
                np.array([0]),
                np.array([1.0]),
                u[None],
                np.array([[0.5, 0.1]]),
                np.array([0.3]),
            )
            data.append((flow, change))
        for a, z in zip(*data, strict=True):
            np.testing.assert_allclose(z, transform.conj().T @ a @ transform, atol=1e-14)

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_four_patch_subspace_includes_a_radial_sliding_direction(self):
        # Two modes per parity. Four surface patches retain a second tangential direction.
        modes = study.basis(2, 2)
        model, shot, report = study.solve(modes)
        self.assertEqual(model.size, 24)
        self.assertEqual(len(shot.events), 32)
        self.assertGreater(report["seed_gap"], 1e-5)
        self.assertLess(report["shoot_gap"], 1e-9)
        self.assertLess(report["replay_gap"], 1e-9)
        self.assertLess(report["symmetry"], 1e-8)
        self.assertGreater(report["min_normal_N"], 2.8)
        self.assertGreater(report["radial_N"], 0.08)
        self.assertAlmostEqual(report["axial_um"], 7.15927252, places=5)
        self.assertAlmostEqual(shot.radius, 0.9819719, places=6)
        x = shot.initial
        d = np.random.default_rng(19).normal(size=len(x))
        d /= np.linalg.norm(d)
        e = 1e-5
        plus = model.run(x + e * d, tangent=False, rtol=1e-12)
        minus = model.run(x - e * d, tangent=False, rtol=1e-12)
        np.testing.assert_allclose(
            (plus.end - minus.end) / (2 * e), shot.period @ d, rtol=0, atol=1e-7
        )
        shifted = modes.cycle(study.HZ, study.LAW, phase=15 * pi / 8)
        state = model.run(x, tangent=False, samples=16).trace[-1]
        other = shifted.run(state)
        self.assertLess(other.error, 1e-8)
        self.assertAlmostEqual(other.radius, shot.radius, places=8)
        with patch.object(model, "entry", lambda *args: None):
            self.assertGreater(model.run(x).radius, 1.0)
