"""Continuous two-tangent history checks against exact motion and a locked H8 orbit."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from math import tau
from unittest.mock import patch

import numpy as np

from nhp.forces.jenkins import Law, project
from nhp.forces.jenkins_reference import ReferenceError, _History, reference
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid, rotate
from nhp.harmonic.jenkins import pairs, phasors
from papers.geometry import MESH
from papers.shroud import sectors, surface


class ReferenceTests(unittest.TestCase):
    def test_circular_slide_and_weak_contraction(self):
        rho = np.array([1.2, 1.000001])
        q = np.zeros((2, 3, 3))
        q[:, 1, 1] = q[:, 2, 2] = rho
        law = Law(1, 1, 1, 1, 32)
        f, opened, slip, gap = reference(q, law)
        self.assertTrue(slip.all() and not opened.any())
        self.assertLess(max(gap), 1e-10)
        a, b = 1 / rho, np.sqrt(1 - 1 / rho**2)
        exact = np.array([[a, -b], [b, a]]).transpose(2, 0, 1)
        np.testing.assert_allclose(f[:, 1:, 1:], exact, rtol=0, atol=1e-9)
        # Same input history, same output even when the sampled cycle is disabled.
        with patch.object(Law, "cycle", side_effect=AssertionError):
            other = reference(q[:1], replace(law, samples=4, method="chord"))[0]
        np.testing.assert_array_equal(other, f[:1])
        coarse = project(q[:1], law)[0]
        chord = project(q[:1], replace(law, method="chord"))[0]
        self.assertLess(abs(chord - f[:1]).max(), 0.1 * abs(coarse - f[:1]).max())

    def test_uniaxial_slip_work_and_sampling_the_exact_orbit(self):
        law = Law(1, 1, 1, 1)
        q = np.zeros((1, 3, 3))
        amp = 1.3
        q[0, 1, 1], q[0, 2, 0] = amp, 0.04
        t = np.arccos(1 - 2 / amp)
        cosine = amp * (t - np.sin(t) * np.cos(t)) / np.pi
        f, _, slide, _ = reference(q, law)
        self.assertTrue(slide[0])
        np.testing.assert_allclose(f[0, 1, :2], [0, cosine], atol=1e-11, rtol=0)
        self.assertAlmostEqual(-np.pi * amp * f[0, 1, 2], 4 * (amp - 1), places=10)
        np.testing.assert_allclose(f[0, 2], 0, atol=1e-12)
        # The stick arc extends to t, followed by T=-1 until π. Repeat with reversed sign.
        theta = np.arange(16) * tau / 16
        half = np.maximum(-1, 1 + amp * (np.cos(theta[:8]) - 1))
        shear = np.r_[half, -half]
        expected = np.array([np.mean(shear), shear @ np.cos(theta) / 8, shear @ np.sin(theta) / 8])
        sampled = reference(q, law, sample_count=16)[0]
        np.testing.assert_allclose(sampled[0, 1], expected, atol=1e-12, rtol=0)
        self.assertGreater(np.max(abs(sampled - f)), 1e-4)

    def test_static_offset_at_an_off_grid_extremum_and_at_two_constraints(self):
        q = np.zeros((3, 3, 3))
        # N=1−0.2 sin θ. At θ=φ, E₁=N+0.3, E₂=0 and c=(−0.3, 0).
        phi = 0.4
        q[1, 0, 2] = -0.2
        q[1, 1] = [1.05, 0.25 * np.cos(phi), -0.2 + 0.25 * np.sin(phi)]
        q[1, 2] = [0, -0.4 * np.sin(phi), 0.4 * np.cos(phi)]
        q[2, 1, 0], q[2, 2, 1] = 1, 0.6
        expected = q.copy()
        expected[1:, 1, 0] -= [0.3, 0.2]
        f, _, slip, gap = reference(q, Law(1, 1, 1, 1))
        np.testing.assert_allclose(f, expected, atol=2e-12, rtol=0)
        self.assertFalse(slip.any() or gap.any())
        frictionless = reference(q, Law(1, 1, 1, 0))[0]
        np.testing.assert_array_equal(frictionless[:, 0], q[:, 0])
        np.testing.assert_array_equal(frictionless[:, 1:], 0)

    def test_shooting_matrix_and_time_shift(self):
        q = np.array([[0, 0.15, 0, 0, 0], [0, 0, 1.3, 0, 0], [0, 0.45, 0, 0, 0.09]])
        law = Law(1, 1, 1, 1)
        history = _History(q, law, 1e-12, 128)
        _, jac, _ = history.cycle(np.zeros(2))
        diff = np.column_stack(
            [(history.cycle(d)[0] - history.cycle(-d)[0]) / (2e-5) for d in 1e-5 * np.eye(2)]
        )
        np.testing.assert_allclose(jac, diff, atol=2e-9, rtol=0)
        before = reference(q[None], law)[0]
        after = reference(rotate(q[None], 0.347), law, panels=128, rtol=1e-11)[0]
        np.testing.assert_allclose(after, rotate(before, 0.347), atol=1e-9, rtol=0)

    def test_grazing_lift_off_degenerate_history_and_invalid_arguments(self):
        q = np.zeros((1, 3, 3))
        law = Law(1, 1, 1, 1, 16)
        for amp in (1, 1.001):
            angle = np.pi / 16
            q[0, 0, 1:] = -amp * np.array([np.cos(angle), np.sin(angle)])
            self.assertGreater(1 - amp * np.cos(angle), 0)  # every uniform sample remains positive
            with self.assertRaisesRegex(ReferenceError, "strictly positive"):
                reference(q, law)
        q[:] = 0
        q[0, 1, 1] = 1.2
        with patch.object(_History, "cycle", return_value=(np.zeros(2), np.eye(2), None)):
            with self.assertRaisesRegex(ReferenceError, "singular"):
                reference(q, law)
        for invalid in (q[0], q[:, :, :2], q * np.nan, q + 1j):
            with self.assertRaises(ValueError):
                reference(invalid, law)
        for options in (dict(rtol=0), dict(panels=1), dict(sample_count=2)):
            with self.assertRaises(ValueError):
                reference(q, law, **options)

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_eo4_hold_the_locked_peak_displacement_fixed(self):
        hz = 2805.434928579
        frames, area, face = sectors(1)
        maps = [frames[h % 2].direct(tau * hz * h) for h in range(4)]
        law = Law(0.22, 0.1, 3, 0.3, 512)
        grid = PhaseGrid(2)
        eq = JenkinsBalance(*surface(face, area, 0).project(maps), area, law, grid=grid)
        orbit = eq.solve()
        x = orbit.displacement
        q = pairs(x.reshape(4, -1))
        self.assertLess(abs(eq.residual(q)).max(), 1e-9)
        angle, _ = grid.phase(q, area)
        e = rotate(eq.scaled(q), angle)
        ref, opened, slip, defect = reference(e, law)
        self.assertTrue(slip.all() and not opened.any())
        self.assertLess(max(defect), 1e-10)

        def work(force):
            reaction = phasors(rotate(force, -angle) * area[:, None, None])
            product = reaction[:, :, 1:] * x[:, :, 1:].conj()
            return np.pi * np.arange(4) @ product.imag.sum(axis=(1, 2))

        self.assertAlmostEqual(work(ref), 19.12575956, delta=2e-6)
        for m, expected in [(64, [1.459, -7.087]), (128, [-1.439, -7.068])]:
            sampled = reference(e, law, sample_count=m)[0]
            returned = project(e, replace(law, samples=m))[0]
            errors = 1e3 * np.array([work(sampled - ref), work(returned - sampled)])  # nJ
            np.testing.assert_allclose(errors, expected, atol=0.002, rtol=0)
