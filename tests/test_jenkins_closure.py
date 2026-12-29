"""Periodic offset selection for weak, two-direction sliding."""

import unittest
from importlib.util import find_spec
from math import tau
from unittest.mock import patch

import numpy as np

from nhp.forces import jenkins
from nhp.forces.jenkins import ClosureError, Law, project
from nhp.forces.jenkins_tangent import TangentError, tangent
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import pairs
from papers.geometry import MESH
from papers.shroud import interpolate, sectors, surface


def old_start(q):
    """Zero plastic offset in physical coordinates means y=d in the translated frame."""

    def seed(elastic, limit):
        # Both controls use unit radius and peak shear >= 1, so the unit is one.
        return q[:, 1:, 0].copy()

    return patch.object(jenkins, "_pair_seed", seed)


def collinear(delta, bias):
    q = np.zeros((1, 3, 3))
    q[0, 1, 1], q[0, 2, 0] = 1 + delta, bias
    return q, Law(1, 1, 1, 1, 32)


class JenkinsClosureTests(unittest.TestCase):
    def test_weak_contraction_no_longer_exhausts_budget(self):
        q, law = collinear(6e-5, 5e-4)
        with old_start(q):
            with self.assertRaises(ClosureError):
                project(q, law)
        force, opened, slipped, defect = project(q, law)
        self.assertTrue(slipped[0] and not opened[0])
        self.assertLess(defect[0], 1e-13)
        np.testing.assert_allclose(force[0, 2], 0, atol=1e-14)
        # Changing a constant transverse elastic offset cannot change the periodic force.
        np.testing.assert_allclose(tangent(q, law)[0, :, 6], 0, atol=1e-12)

    def test_small_history_gap_can_hide_spurious_transverse_force(self):
        q, law = collinear(1e-7, 2e-4)
        with old_start(q):
            before, _, _, gap = project(q, law)
        self.assertLess(gap[0], 1e-10)
        self.assertGreater(before[0, 2, 0], 1.9e-4)
        after, _, slipped, gap = project(q, law)
        self.assertTrue(slipped[0])
        self.assertLess(gap[0], 1e-13)
        np.testing.assert_allclose(after[0, 2], 0, atol=1e-14)

    def test_second_harmonic_still_requires_a_certified_seed_after_centering(self):
        # A transverse cosine has the same positive bias at both slipping extrema.
        # Removing the DC alone cannot cure this weak contraction.
        for delta, bias in ((6e-5, 5e-4), (1e-7, 2e-4)):
            base, law = collinear(delta, 0.0)
            q = np.pad(base, ((0, 0), (0, 0), (0, 2)))
            q[0, 2, 3] = bias
            with old_start(q):
                if delta > 1e-6:
                    with self.assertRaises(ClosureError):
                        project(q, law)
                else:
                    wrong, _, _, gap = project(q, law)
                    self.assertLess(gap[0], 1e-10)
                    self.assertGreater(abs(wrong[0, 2, 0] + bias), 1.9e-4)
            f, _, slipped, gap = project(q, law)
            self.assertTrue(slipped[0])
            self.assertLess(gap[0], 1e-13)
            np.testing.assert_allclose(f[0, 2], [-bias, 0.0, 0.0, bias, 0.0], atol=1e-14, rtol=0)

    def test_phase_order_rotation_and_unequal_radii(self):
        # Unit friction radius plus 0.1 cos θ. The offset jumps by ±2δ at the two extrema.
        delta = 6e-5
        theta = np.arange(32) * tau / 32
        radius = 1 + 0.1 * np.cos(theta)
        elastic = np.array([(1 + delta) * np.cos(theta), np.zeros(len(theta))])
        exact = elastic.copy()
        exact[0] += 0.1 + np.repeat([-delta, delta], 16)
        turn = np.array([[0.8, -0.6], [0.6, 0.8]])
        for shift in (0, 7, 19):
            e = np.stack([elastic + [[bias], [0.01]] for bias in (0.3, -0.3)])
            e = turn @ np.roll(e, shift, axis=2)
            r = np.tile(np.roll(radius, shift), (2, 1))
            target = np.tile(turn @ np.roll(exact, shift, axis=1), (2, 1, 1))
            seed = jenkins._pair_seed(e, r)
            np.testing.assert_allclose(seed, (target - e)[:, :, -1], atol=1e-14, rtol=0)
            force, defect, slipped = jenkins._periodic(e, r, jenkins._cycle)
            np.testing.assert_allclose(force, target, atol=1e-14, rtol=0)
            self.assertTrue(slipped.all())
            self.assertLess(max(defect), 1e-13)

    def test_transverse_bias_does_not_change_the_two_limiting_disks(self):
        theta = np.arange(32) * tau / 32
        e = np.array([[(1 + 6e-5) * np.cos(theta), 0.9 * np.sin(theta)]])
        r = np.ones((1, len(theta)))
        shifted = e.copy()
        shifted[0, 1] += 1.0
        result = jenkins._periodic(shifted, r, jenkins._cycle)[0]
        original = jenkins._periodic(e, r, jenkins._cycle)[0]
        np.testing.assert_allclose(result, original, atol=1e-14, rtol=0)
        np.testing.assert_allclose(result[0, 1], e[0, 1], atol=1e-14, rtol=0)

    def test_touch_and_a_third_violated_disk_do_not_gain_an_invented_sliding_path(self):
        q, law = collinear(0, 5e-4)
        self.assertFalse(project(q, law)[2][0])
        with self.assertRaises(TangentError):
            tangent(q, law)
        # Circular slip visits many disks. Two antipodal disks alone cannot certify this cycle.
        theta = np.arange(32) * tau / 32
        e = 1.2 * np.array([[np.cos(theta), np.sin(theta)]])
        r = np.ones((1, 32))
        np.testing.assert_array_equal(jenkins._pair_seed(e, r), 0)
        self.assertTrue(jenkins._periodic(e, r, jenkins._cycle)[2][0])
        with patch.object(jenkins, "_pair_seed", side_effect=AssertionError):
            chord = Law(1, 1, 1, 1, 32, "chord")
            self.assertTrue(jenkins._periodic(e, r, chord.cycle)[2][0])

    def test_unclosed_history_is_still_explicit(self):
        def drifting(e, r, c):
            return e, c + 0.1, np.ones(len(e), bool)

        with self.assertRaisesRegex(ClosureError, "did not close"):
            jenkins._periodic(np.ones((1, 2, 4)), np.ones((1, 4)), drifting)

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_locked_eo4_2803_hz_matches_direct_receptance(self):
        frames, area, face = sectors(1)
        model = surface(face, area, 0)
        law = Law(0.22, 0.10, 3.0, 0.30, 32)

        def maps(hz):
            return [frames[h % 2].direct(tau * hz * h) for h in range(4)]

        def solve(data):
            system = JenkinsBalance(*model.project(data), area, law, grid=PhaseGrid(2))
            orbit = system.solve()
            q = pairs(orbit.displacement.reshape(4, -1))
            self.assertLess(np.max(abs(system.residual(q))), 1e-9)
            self.assertLess(max(orbit.defect), 1e-10)
            self.assertTrue(orbit.slipped.all() and not orbit.opened.any())
            return abs(area @ orbit.displacement[1, :, 2]) / 2, orbit.work.sum()

        modes = [frame.modes(count=48) for frame in frames]
        predicted = solve(interpolate(maps(2800), modes, 2800, 2803.0))
        direct = solve(maps(2803))
        np.testing.assert_allclose(predicted, direct, atol=1e-6, rtol=0)
        np.testing.assert_allclose(direct, [7.120223, 19.098151], atol=2e-6, rtol=0)
