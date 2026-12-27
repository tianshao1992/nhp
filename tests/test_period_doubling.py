"""Regression tests for the 53 Hz branch under a 106 Hz drive."""

import unittest
from dataclasses import replace
from importlib import import_module

import numpy as np

from nhp.continuation.section import correct_section, trace_sections

pd = import_module("papers.2003_friction_interface.period_doubling")


class TurningPointTests(unittest.TestCase):
    def test_pair_of_crossings_hidden_in_a_step(self):
        def trial(panels, extrema):
            shot = pd.Shooting(panels, extrema=extrema)
            x, v = np.split(shot.seed[:-1], 2)
            radius = np.hypot(shot.B[0] @ x, shot.B[0] @ v)
            shot.delta[:] = [-radius + 1e-5, -10.0]
            return shot.integrate(shot.seed, keep=True)

        miss, arcs = trial(64, False)
        self.assertEqual(len(arcs), 1)
        self.assertEqual(np.max(abs(miss[:, -1])), 0)
        caught, arcs = trial(64, True)
        fine, reference = trial(1024, False)
        self.assertEqual(len(arcs), len(reference))
        self.assertAlmostEqual(arcs[1][1] - arcs[1][0], 0.01004585395, delta=1e-9)
        np.testing.assert_allclose(caught, fine, rtol=0, atol=1e-9)
        self.assertGreater(np.max(abs(caught[:, -1])), 1e-8)


class PeriodDoublingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shot = pd.Shooting(extrema=True)
        cls.two = pd.TwoPeriod(shot)
        ends = []
        for k in (8.0, 9.0):
            seed = shot.seed.copy()
            seed[-1] = np.log(k)
            normal = np.zeros_like(seed)
            normal[-1] = 1.0
            ends.append(correct_section(shot.linearize, seed, normal))
        [(_, cls.flip)] = shot.flips(ends)
        cls.first = cls.two.start(cls.flip)

    def test_shift_by_T_and_variational_matrix(self):
        z = self.first.state
        a, b = np.split(z[:-1], 2)
        self.assertGreater(np.linalg.norm(a - b), 0.03)
        row = self.two.measure(self.first, check=True)
        other = self.two.measure(replace(self.first, state=np.r_[b, a, z[-1]]))
        for key in ("radius", "half_um", "drive_um"):
            self.assertAlmostEqual(row[key], other[key], delta=1e-9)
        collapsed = replace(self.first, state=np.r_[a, a, z[-1]])
        with self.assertRaisesRegex(ArithmeticError, "Collapsed"):
            self.two.measure(collapsed)
        d = np.linspace(-1.0, 1.0, len(z))
        _, J, c = self.two.linearize(z)
        h = 1e-6 * d
        fd = (self.two.linearize(z + h)[0] - self.two.linearize(z - h)[0]) / 2e-6
        np.testing.assert_allclose(J @ d[:-1] + c * d[-1], fd, atol=1e-7, rtol=0)

    def test_three_orbits_and_convergence_to_a_wrong_period(self):
        path = self.two.follow(self.first, 12, 0.05)
        events = list(pd.stiffness_events(self.two.linearize, path, [10.8]))
        self.assertEqual(
            [label for label, p in events], ["k=10.8", "fold", "k=10.8", "fold", "k=10.8"]
        )
        rows = [self.two.measure(p, check=True) for _, p in events]
        np.testing.assert_allclose(
            [r["kn"] for r in rows[1::2]], [11.16018005, 10.25296458], atol=1e-6
        )
        self.assertEqual([r["radius"] < 1 for r in rows[::2]], [True, False, True])
        self.assertLess(max(r["replay_um"] for r in rows), 1e-7)

        # Even a projected 2T seed can return a repeated T orbit when H is too small.
        coarse = pd.HalfFrequency(6)
        eq = coarse.balance(10.8)
        seed = coarse.project(self.two, events[0][1].state)
        orbit, lin = eq.newton(seed, with_tangent=True)
        self.assertGreater(np.linalg.norm(seed[1::2]), 0.1)
        self.assertLess(np.max(abs(lin.residual)), 1e-9)
        self.assertLess(np.linalg.norm(orbit.displacement[1::2]), 1e-8)

        # The H14 continuation starts from the T flip alone.
        hb = pd.HalfFrequency(14)
        self.assertFalse(np.any(hb.free[1]))
        start = hb.start(self.two, self.flip)
        points = list(
            trace_sections(hb.linearize, start, lambda p: np.exp(p.state[-1]) >= 12, step=0.05)
        )
        hits = [
            hb.measure(p, shoot=self.two)
            for k, p in pd.stiffness_events(hb.linearize, points, [10.8])
            if k != "fold"
        ]
        np.testing.assert_allclose(
            [r["half_um"] for r in hits], [r["half_um"] for r in rows[::2]], rtol=0.004
        )
        self.assertGreater(max(r["defect_um"] for r in hits), 0.01)
