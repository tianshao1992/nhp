"""Independent half-angle force checks. The standard reference still uses solve_ivp."""

import unittest
from importlib.util import find_spec
from math import tau
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad_vec

from nhp.forces.jenkins import Law
from nhp.forces.jenkins_half_angle import project
from nhp.forces.jenkins_open import reference
from nhp.forces.jenkins_reference import ReferenceError
from nhp.harmonic.distributed import rotate
from nhp.harmonic.jenkins import pairs, phasors
from papers.geometry import MESH
from papers.shroud import sectors, surface
from tests.test_jenkins_open import manufactured


def narrow_radius(delta, load):
    """Exact sliding path with N=sin θ (δ+cos² θ) and u=(cos 2θ,sin 2θ)."""
    q = np.zeros((3, 11))
    a, b = delta + 0.25, 0.25
    q[0, [2, 6]] = a, b
    q[1, [2, 6, 10]] = (b - a) / 2, a / 2, b / 2
    q[2, [1, 5, 9]] = (a + b) / 2, -a / 2, -b / 2
    q[1, 4] = load / 2
    q[2, 3] = -load / 2

    def integrand(t):
        normal = np.sin(t) * (delta + np.cos(t) ** 2)
        force = normal * np.array([1, np.cos(2 * t), np.sin(2 * t)])
        orders = np.arange(1, 6) * t
        row = np.column_stack([np.cos(orders), np.sin(orders)])
        return np.outer(force, np.r_[1, 2 * row.ravel()]) / tau

    return q, quad_vec(integrand, 0, np.pi, epsabs=1e-13)[0]


class JenkinsHalfAngleTests(unittest.TestCase):
    def test_reversed_velocity_multiple_arcs_and_strong_sliding(self):
        for n, k, load in [(1, 2, 0.01), (2, 1, 2.3), (1, 2, 300)]:
            with self.subTest(n=n, k=k, load=load):
                q, exact = manufactured(n, k, load)
                force, opened, slipped, defect = project(q[None], Law(1, 1, 0, 1))
                np.testing.assert_allclose(force[0], exact, atol=2e-11, rtol=0)
                self.assertAlmostEqual(opened[0], 0.5, places=12)
                self.assertTrue(slipped[0])
                self.assertEqual(defect[0], 0)

    def test_interior_minimum_requires_local_refinement(self):
        q, exact = narrow_radius(1e-4, 0.1)
        law = Law(1, 1, 0, 1)
        with patch("nhp.forces.jenkins_half_angle._MAX_CHANGE", np.inf):
            coarse = project(q[None], law)[0][0]
        self.assertGreater(abs(coarse - exact).max(), 1e-7)
        for panels in (64, 128):
            actual = project(q[None], law, panels=panels)[0][0]
            np.testing.assert_allclose(actual, exact, atol=2e-11, rtol=0)
        unresolved, _ = narrow_radius(1e-8, 0.1)
        with self.assertRaisesRegex(ReferenceError, "half-angle"):
            project(unresolved[None], law)

    def test_strict_contact_rotation_and_shooting(self):
        # With constant R=1 and E=ρ(cos θ,sin θ), slip leads E by acos(1/ρ).
        q = np.zeros((2, 3, 3))
        rho = np.array([1.2, 3.0])
        q[:, 1, 1] = q[:, 2, 2] = rho
        force, opened, slipped, defect = project(q, Law(1, 1, 1, 1))
        lead = np.arccos(1 / rho)
        target = np.zeros_like(q)
        target[:, 1, 1] = target[:, 2, 2] = np.cos(lead)
        target[:, 1, 2] = -np.sin(lead)
        target[:, 2, 1] = np.sin(lead)
        np.testing.assert_allclose(force, target, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(opened, 0)
        self.assertTrue(slipped.all())
        self.assertLess(defect.max(), 1e-10)

    def test_stick_slip_release_across_periodic_cut(self):
        q = 0.5 * np.random.default_rng(1998).normal(size=(2, 3, 7))
        q[0, 0] = [-0.7, 0, 0, 1.2, 0, 0, 0]
        q[1, 0] = [-1, 0.3, 0.1, 0.9, 0.2, 0.5, 0.05]
        law = Law(2, 3, 1, 1)
        expected = reference(q, law)
        shifted = rotate(q, 0.39)
        saved = shifted.copy()
        force, opened, slipped, _ = project(shifted, law)
        np.testing.assert_array_equal(shifted, saved)
        np.testing.assert_allclose(force, rotate(expected[0], 0.39), atol=1e-10, rtol=0)
        np.testing.assert_allclose(opened, expected[1], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(slipped, expected[2])

    def test_axial_reversal_static_and_completely_open(self):
        q = np.zeros((5, 3, 7))
        q[:, 1, 1] = [1.2, 3, 30, 0.2, 0.8]
        q[-1, 0, 0] = -2
        law = Law(1, 1, 1, 0.5)
        expected = reference(q, law)
        force, opened, slipped, _ = project(q, law)
        np.testing.assert_allclose(force, expected[0], atol=2e-10, rtol=0)
        np.testing.assert_array_equal(force[:, 2], 0)
        np.testing.assert_array_equal(opened, [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(slipped, [True, True, True, False, False])

    def test_errors_do_not_switch_to_the_ode(self):
        q = np.zeros((1, 3, 3))
        q[0, 0, 1] = 1
        with self.assertRaisesRegex(ReferenceError, "Grazing"):
            project(q, Law(1, 1, 1, 0.5))
        q[0, 1, 2] = 1
        with self.assertRaisesRegex(ReferenceError, "Too many half-angle"):
            project(q, Law(1, 1, 0, 0.5), panels=20000)
        with self.assertRaises(ValueError):
            project(q[0], Law(1, 1, 0, 0.5))

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_eo4_mixed_surface_matches_reference_work(self):
        frames, area, face = sectors(1)
        maps = [frames[h % 2].direct(tau * 2800 * h) for h in range(4)]
        law = Law(0.22, 0.10, 0.105, 0.30, 128)
        orbit = surface(face, area, 0).solve(maps, law)
        x = orbit.displacement
        q = pairs(x.reshape(4, -1)) * np.array([law.kn, law.kt, law.kt])[:, None]
        force, opening, slip, defect = project(q, law)
        self.assertEqual(np.count_nonzero(opening > 0), 4)
        self.assertTrue(slip.all())
        self.assertLess(defect.max(), 1e-10)
        product = phasors(force * area[:, None, None])[:, :, 1:] * x[:, :, 1:].conj()
        work = np.pi * np.arange(4) @ product.imag.sum(axis=(1, 2))
        self.assertAlmostEqual(work, 0.95039413, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
