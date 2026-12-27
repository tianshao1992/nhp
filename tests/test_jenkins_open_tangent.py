"""Continuous derivatives of moving contact arcs and two-dimensional sliding."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from math import tau
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import beta, betainc

from nhp.forces.analytic.friction import prepare
from nhp.forces.friction import Friction
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_half_angle import project as half_angle
from nhp.forces.jenkins_open import _Arc, reference
from nhp.forces.jenkins_open_tangent import _Variation, open_tangent
from nhp.forces.jenkins_quadrature import collocate, refine
from nhp.forces.jenkins_reference import _NODES, ReferenceError
from nhp.forces.jenkins_tangent import preload_derivative
from nhp.harmonic.jenkins import pairs
from papers.geometry import MESH
from papers.shroud import sectors, surface
from tests.test_jenkins_open import manufactured


def phase_rate(q):
    """Exact coefficient derivative for a uniform shift of the phase origin."""
    orders = np.arange(1, q.shape[-1] // 2 + 1)
    out = np.zeros_like(q)
    out[..., 1::2] = orders * q[..., 2::2]
    out[..., 2::2] = -orders * q[..., 1::2]
    return out


def shear_scale(k, load):
    """Independent projection of δη for δE=E, N=sin θ and constant sliding rate."""
    a, b = 1 + load / 2, 1 - load / 2
    h = k + 1

    def derivative(t):
        eta = 2 * k * beta(a, b) * betainc(a, b, np.sin(t / 2) ** 2) * np.tan(t / 2) ** (-load)
        phase = np.arange(1, h + 1) * t
        row = np.stack([np.cos(phase), np.sin(phase)], axis=1)
        rate = np.array([0, -np.sin(k * t), np.cos(k * t)]) * eta
        return np.outer(rate, np.r_[1, 2 * row.ravel()]) / tau

    return quad_vec(derivative, 0, np.pi, epsabs=1e-12, epsrel=1e-12)[0]


class JenkinsQuadratureTests(unittest.TestCase):
    def test_nonuniform_steps_and_multiple_forcing_columns(self):
        t = np.array([0.0, 0.02, 0.3, 0.4, 1.0])
        half = np.diff(t) / 2
        z = (t[:-1, None] + half[:, None] * (1 + _NODES)).ravel()
        # η₁=cos z, η₂=z², d=2+z.
        d = 2 + z
        self.assertIs(refine(t, d), t)
        exact = np.column_stack([np.cos(z), z**2])
        rhs = np.column_stack([-np.sin(z), 2 * z]) + d[:, None] * exact
        initial = np.array([1.0, 0.0])
        values, end = collocate(half, d, rhs, initial)
        np.testing.assert_array_equal(initial, [1.0, 0.0])
        np.testing.assert_allclose(values, exact, atol=2e-12, rtol=0)
        np.testing.assert_allclose(end, [np.cos(1), 1], atol=2e-13, rtol=0)

    def test_underresolved_decay_is_subdivided_before_collocation(self):
        # A single step can be stable and still fail to resolve η=exp(−37.5z).
        d = np.full(len(_NODES), 37.5)
        with self.assertRaisesRegex(ReferenceError, "Refine"):
            collocate(np.array([0.5]), d, np.zeros((len(d), 1)), np.ones(1))
        t = refine(np.array([0.0, 1.0]), d)
        half = np.diff(t) / 2
        z = (t[:-1, None] + half[:, None] * (1 + _NODES)).ravel()
        values, end = collocate(half, np.full_like(z, 37.5), np.zeros((len(z), 1)), np.ones(1))
        np.testing.assert_allclose(values[:, 0], np.exp(-37.5 * z), atol=1e-10, rtol=0)
        np.testing.assert_allclose(end, np.exp(-37.5), atol=1e-15, rtol=0)
        with self.assertRaisesRegex(ReferenceError, "Unresolved"):
            refine(np.array([0.0, 1.0]), d * np.inf)


class JenkinsOpenTangentTests(unittest.TestCase):
    def test_terminal_slip_is_not_hidden_by_large_normal_coefficients(self):
        # T=a(1+sin θ) until θs=π/2−2 atan(a/r), then T=r cos θ until lift-off.
        a = 0.01
        law = Law(1, 1, 0, 1)
        for r in [1e6, 1e9, 1e12]:
            q = np.array([[[0.0, r, 0.0], [0.0, 0.0, a], [0.0, 0.0, 0.0]]])
            arc = _Arc(q[0], 1.0, -tau / 4, tau / 4, 1e-10, 64)
            start = arc.entry(arc.a, -arc.values(arc.a)[1:])
            width = 2 * np.arctan(a / r)
            self.assertAlmostEqual(arc.b - start, width, delta=1e-15)
            f, _, slipped, _, jac = open_tangent(q, law)
            g, _, second, _ = half_angle(q, law)
            self.assertTrue(slipped[0] and second[0])
            self.assertAlmostEqual(f[0, 1, 0], a * (np.pi - width) / tau, delta=1e-14)
            self.assertAlmostEqual(jac[0, 3, 5], (np.pi - width - np.sin(width)) / tau, delta=1e-12)
            np.testing.assert_allclose(g[0, 1], f[0, 1], atol=1e-14, rtol=0)

    def test_unrepresentable_terminal_slip_is_not_reported_as_stick(self):
        q = np.array([[[0.0, 1e15, 0.0], [0.0, 0.0, 0.01], [0.0, 0.0, 0.0]]])
        with self.assertRaisesRegex(ReferenceError, "too close to lift-off"):
            open_tangent(q, Law(1, 1, 0, 1))

    def check_direction(self, q, law, step=1e-6):
        saved = q.copy()
        *outputs, jac = open_tangent(q, law)
        np.testing.assert_array_equal(q, saved)
        for actual, expected in zip(outputs, reference(q, law)):
            np.testing.assert_array_equal(actual, expected)

        def action(direction):
            return (jac @ direction.reshape(len(q), -1, 1)).reshape(q.shape)

        direction = np.random.default_rng(72).normal(size=q.shape)
        delta = reference(q + step * direction, law)[0] - reference(q - step * direction, law)[0]
        np.testing.assert_allclose(action(direction), delta / (2 * step), atol=2e-7, rtol=0)
        np.testing.assert_allclose(action(phase_rate(q)), phase_rate(outputs[0]), atol=2e-9, rtol=0)
        # Adding a constant to E merely changes the reset offset by its opposite.
        w = q.shape[-1]
        np.testing.assert_array_equal(jac[:, :, [w, 2 * w]], 0)
        return jac

    def test_motion_of_multiple_closed_windows_and_preload(self):
        q = 0.5 * np.random.default_rng(1998).normal(size=(2, 3, 7))
        q[0, 0] = [-0.7, 0, 0, 1.2, 0, 0, 0]
        q[1, 0] = [-1, 0.3, 0.1, 0.9, 0.2, 0.5, 0.05]
        law = Law(2, 3, 1, 1)
        jac = self.check_direction(q, law)
        plus = reference(q, replace(law, preload=1 + 1e-5))[0]
        minus = reference(q, replace(law, preload=1 - 1e-5))[0]
        np.testing.assert_allclose(
            preload_derivative(jac), (plus - minus) / 2e-5, atol=1e-7, rtol=0
        )

    def test_uniaxial_blocks_against_independent_event_derivative(self):
        # Initial stick, immediate slip, all stick, then a mixed history.
        law = Law(1, 1, 0, 0.5)
        q = np.zeros((4, 3, 7))
        q[:, 0, 1] = 1
        q[:, 1, :3] = [[0, 0, 1], [0, 1, 0], [0, 0.2, 0], [0, 0.2, 0.15]]
        jac = open_tangent(q, law)[-1]
        force = Friction((0, 1), 1, 1, 0, 0.5, integration="event")
        keep = np.arange(16).reshape(-1, 2)[np.r_[0, 2:8], ::-1].T.ravel()
        for i, point in enumerate(q):
            data = np.insert(point[[1, 0]], 1, 0.0, axis=1).T.reshape(-1, 2, 2)
            expected = prepare(force, data, 512).jacobian[np.ix_(keep, keep)]
            np.testing.assert_allclose(jac[i, :14, :14], expected, atol=1e-10, rtol=0)

    def test_reversed_velocity_needs_transverse_tail(self):
        k, load = 2, 0.01
        q, _ = manufactured(1, k, load)
        direction = q.copy()
        direction[0] = 0
        target = shear_scale(k, load)
        law = Law(1, 1, 0, 1)

        def error():
            jac = open_tangent(q[None], law)[-1][0]
            predicted = (jac @ direction.ravel()).reshape(q.shape)
            return np.max(abs(target - predicted))

        with patch.object(_Variation, "transverse_tail", return_value=0.0):
            self.assertGreater(error(), 3e-7)
        self.assertLess(error(), 1e-10)

    def test_stiff_slip_respects_positive_homogeneity(self):
        q, expected = manufactured(1, 2, 300)
        jac = open_tangent(q[None], Law(1, 1, 0, 1))[-1][0]
        np.testing.assert_allclose(jac @ q.ravel(), expected.ravel(), atol=1e-9, rtol=0)

    def test_frictionless_and_detached_limits(self):
        q = np.zeros((2, 3, 3))
        q[0, 0, :2] = [-1, 1]
        q[1, 0, 0] = -2
        q[:, 1:] = 1
        jac = self.check_direction(q, Law(1, 1, 1, 0))
        self.assertAlmostEqual(jac[0, 0, 0], 0.5, places=13)
        np.testing.assert_array_equal(jac[:, 3:], 0)
        jac = open_tangent(q[1:], Law(1, 1, 1, 0.3))[-1]
        np.testing.assert_array_equal(jac, 0)
        self.assertEqual(preload_derivative(jac)[0, 0, 0], -1)

    def test_unsupported_full_contact_and_grazing(self):
        q = np.zeros((1, 3, 5))
        law = Law(1, 1, 1, 1)
        with self.assertRaisesRegex(ReferenceError, "separation interval"):
            open_tangent(q, law)
        q[0, 0, 2] = 1
        with self.assertRaisesRegex(ReferenceError, "Grazing normal"):
            open_tangent(q, law)
        # N=sin θ and E₁=sin² θ. Stick touches the disk at π/2 but does not slip.
        q[0, 1, [0, 3]] = [0.5, -0.5]
        with self.assertRaisesRegex(ReferenceError, "Grazing touch"):
            open_tangent(q, replace(law, preload=0))
        with self.assertRaises(ValueError):
            open_tangent(q[0], law)

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_eo4_held_orbit_in_mixed_contact(self):
        frames, area, face = sectors(1)
        maps = [frames[h % 2].direct(tau * 2800 * h) for h in range(4)]
        law = Law(0.22, 0.10, 0.105, 0.30, 128)
        orbit = surface(face, area, 0).solve(maps, law)
        active = np.flatnonzero(orbit.opened > 0)
        self.assertEqual(len(active), 4)
        q = pairs(orbit.displacement.reshape(4, -1)) * np.array([0.22, 0.10, 0.10])[:, None]
        self.check_direction(q[active[:1]], law)


if __name__ == "__main__":
    unittest.main()
