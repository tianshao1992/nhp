"""Contact loss, reattachment and angular motion near zero normal force."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from math import tau

import numpy as np
from scipy.integrate import quad_vec

from nhp.forces.analytic.friction import prepare
from nhp.forces.friction import Friction
from nhp.forces.jenkins import Law, project
from nhp.forces.jenkins_open import reference
from nhp.forces.jenkins_reference import ReferenceError
from nhp.forces.jenkins_reference import reference as closed_reference
from nhp.harmonic.distributed import rotate
from nhp.harmonic.jenkins import pairs, phasors
from papers.geometry import MESH
from papers.shroud import sectors, surface


def manufactured(n, k, slip):
    """N=sin(nθ), T=N u, E=T−slip u⊥/k. On every closed arc c′=−slip u."""
    h = n + k
    orders = np.arange(1, h + 1)

    def basis(t):
        phase = np.asarray(t)[..., None] * orders
        row = np.stack([np.cos(phase), np.sin(phase)], axis=-1)
        values = row.reshape(*phase.shape[:-1], 2 * h)
        return np.concatenate([np.ones_like(phase[..., :1]), values], axis=-1)

    def target(t):
        normal = np.sin(n * t)
        return np.array([normal, normal * np.cos(k * t), normal * np.sin(k * t)])

    # Recover the exact band-limited input and integrate the known traction independently.
    t = tau * np.arange(4 * h + 3) / (4 * h + 3)
    trial = target(t)
    trial[1:] += slip / k * np.array([np.sin(k * t), -np.cos(k * t)])
    scale = np.r_[1, np.full(2 * h, 2)]
    q = (trial @ basis(t)) * scale / len(t)
    q[abs(q) < 2e-14] = 0

    def integrand(t):
        return np.outer(target(t), basis(t)) * scale / tau

    expected = sum(
        quad_vec(integrand, j * tau / n, (j + 0.5) * tau / n, epsabs=1e-13)[0] for j in range(n)
    )
    return q, expected


class JenkinsOpenTests(unittest.TestCase):
    def test_manufactured_curved_slip_including_reversed_velocity_and_stiff_rate(self):
        for n, k, load in [(1, 2, 0.01), (2, 1, 2.3), (1, 2, 300.0)]:
            with self.subTest(n=n, k=k, load=load):
                q, exact = manufactured(n, k, load)
                f, opened, slip, defect = reference(q[None], Law(1, 1, 0, 1))
                self.assertTrue(slip[0])
                self.assertEqual(defect[0], 0)
                self.assertAlmostEqual(opened[0], 0.5, places=12)
                np.testing.assert_allclose(f[0], exact, atol=3e-10, rtol=0)

    def test_uniaxial_against_independent_event_intervals(self):
        law = Law(1, 1, 0, 0.5)
        q = np.zeros((4, 3, 7))
        q[:, 0, 1] = 1
        q[:, 1, :3] = [[0, 0, 1], [0, 1, 0], [0, 0.2, 0], [0, 0.2, 0.15]]
        f, opening, slide, _ = reference(q, law)
        np.testing.assert_array_equal(slide, [True, True, False, True])
        np.testing.assert_allclose(opening, 0.5, atol=1e-14, rtol=0)
        for i, point in enumerate(q):
            force = Friction((0, 1), 1, 1, 0, 0.5, integration="event")
            data = np.insert(point[[1, 0]], 1, 0.0, axis=1).T.reshape(-1, 2, 2)
            result = prepare(force, data, 512).force.reshape(-1, 2)
            expected = result[np.r_[0, 2:8], ::-1].T
            np.testing.assert_allclose(f[i, :2], expected, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(f[i, 2], 0)

    def test_periodic_cut_bias_and_return_map_refinement(self):
        q = 0.5 * np.random.default_rng(1998).normal(size=(2, 3, 7))
        q[0, 0] = [-0.7, 0, 0, 1.2, 0, 0, 0]
        q[1, 0] = [-1, 0.3, 0.1, 0.9, 0.2, 0.5, 0.05]
        law = Law(2, 3, 1, 1)
        f, o, s, _ = reference(q, law)
        shifted = rotate(q, 0.39)
        shifted[:, 1:, 0] += [1e5, -1e5]
        shifted_f, opening, slide, _ = reference(shifted, law, rtol=1e-11, panels=128)
        np.testing.assert_allclose(shifted_f, rotate(f, 0.39), atol=2e-9, rtol=0)
        np.testing.assert_allclose(o, opening, atol=1e-13, rtol=0)
        np.testing.assert_array_equal(s, slide)
        coarse = project(q, law)[0]
        fine = project(q, replace(law, samples=1024))[0]
        self.assertLess(np.max(abs(fine - f)), 0.1 * np.max(abs(coarse - f)))

    def test_narrow_contact_moment_and_full_detachment(self):
        # Width ~2e−5 rad. Direct subtraction of the sine and cosine terms loses digits.
        q = np.zeros((2, 3, 3))
        q[0, 0, :2] = [-np.cos(1e-5), 1.0]
        q[1, 0, 0] = -2
        q[:, 1:] = 1
        f, o, s, _ = reference(q, Law(1, 1, 0, 0))
        angle = np.arccos(-q[0, 0, 0])
        exact = angle**3 / (3 * np.pi) * (1 - angle**2 / 10)
        self.assertAlmostEqual(f[0, 0, 0] / exact, 1, delta=1e-9)
        self.assertAlmostEqual(o[0], 1 - angle / np.pi, delta=1e-10)
        np.testing.assert_array_equal(f[:, 1:], 0)
        self.assertFalse(s.any())
        f, o, s, _ = reference(q[1:], Law(1, 1, 0.7, 0.3))
        self.assertEqual(o[0], 1)
        self.assertFalse(s[0])
        np.testing.assert_array_equal(f[0, 0], [-0.7, 0, 0])

    def test_strict_contact_and_unsupported_events(self):
        q = np.zeros((1, 3, 3))
        q[0, 1, 1] = q[0, 2, 2] = 1.2
        law = Law(1, 1, 1, 1)
        for a, b in zip(reference(q, law), closed_reference(q, law)):
            np.testing.assert_array_equal(a, b)
        q[0, 0, 1] = 1
        with self.assertRaisesRegex(ReferenceError, "Grazing"):
            reference(q, law)
        q[:] = 0
        q[0, 0, 2] = q[0, 1, 2] = 1
        with self.assertRaisesRegex(ReferenceError, "recontact speed"):
            reference(q, replace(law, preload=0))
        for invalid in (q[0], q[:, :, :2], q * np.nan, q + 1j):
            with self.assertRaises(ValueError):
                reference(invalid, law)
        for options in (dict(rtol=0), dict(panels=1)):
            with self.assertRaises(ValueError):
                reference(q, law, **options)

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_eo4_fixed_orbits_across_loss_of_contact(self):
        frames, area, face = sectors(1)
        maps = [frames[h % 2].direct(tau * 2800 * h) for h in range(4)]
        model = surface(face, area, 0)
        for preload, count, target in [
            (0.08, 16, 0.73676885),
            (0.105, 4, 0.95039413),
            (0.12, 0, 1.08656741),
        ]:
            with self.subTest(P=preload):
                law = Law(0.22, 0.10, preload, 0.30, 128)
                orbit = model.solve(maps, law)
                x = orbit.displacement
                q = pairs(x.reshape(4, -1)) * np.array([0.22, 0.10, 0.10])[:, None]
                f, opening, slip, defect = reference(q, law)
                self.assertEqual(np.count_nonzero(opening > 0), count)
                self.assertTrue(slip.all())
                self.assertLess(defect.max(), 1e-10)
                np.testing.assert_allclose(opening, orbit.opened, atol=1e-12, rtol=0)
                product = phasors(f * area[:, None, None])[:, :, 1:] * x[:, :, 1:].conj()
                work = np.pi * np.arange(4) @ product.imag.sum(axis=(1, 2))
                self.assertAlmostEqual(work, target, delta=1e-6)
                fine = project(q, replace(law, samples=512))[0]
                self.assertLess(abs(fine - f).max(), 5e-6)
