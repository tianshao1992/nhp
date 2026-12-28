"""Velocity impulses across singular phase cuts, peak correction and H8 replay."""

import unittest
from copy import copy
from importlib import import_module
from importlib.util import find_spec
from math import pi, tau
from types import SimpleNamespace

import numpy as np

from nhp.analysis.jenkins_cycle import SwitchError
from papers.geometry import MESH
from tests.test_jenkins_cycle import exact_case

study = import_module("papers.2018_instability_boundary.jenkins_impulse")


def scalar():
    model, y, _, exact = exact_case()
    shot = model.run(y)
    paths = study.ring.arcs(model, shot)
    data = SimpleNamespace(block=lambda r, hz, law: model, weights=lambda hz, classes: np.ones(1))
    return study.Impulse(data, model, paths, 1.0, 0), shot, exact


class ImpulseTests(unittest.TestCase):
    def test_starting_in_slide_preserves_the_nonlinear_orbit(self):
        launch, shot, _ = scalar()
        phase = pi / 2
        arc = launch._arc(phase)
        np.testing.assert_array_equal(arc.active, [0])
        system = copy(launch.system)
        system.phase += phase
        y = arc.state(phase)
        mask = np.array([True])
        result = system.run(y, tangent=False, initial_sliding=mask)
        np.testing.assert_array_equal(mask, [True])
        self.assertLess(result.error, 1e-10)
        self.assertEqual(len(result.events), len(shot.events))
        with self.assertRaisesRegex(ValueError, "only nonlinear"):
            system.run(y, initial_sliding=mask)
        for bad in ([1], [True, False], True):
            with self.assertRaisesRegex(ValueError, "boolean"):
                system.run(y, initial_sliding=bad, tangent=False)
        with self.assertRaisesRegex(SwitchError, "strictly inside"):
            system.run(y, tangent=False)
        with self.assertRaisesRegex(SwitchError, "friction circle"):
            system.run(y + [0.0, 0.0, 0.02, 0.0], initial_sliding=mask, tangent=False)
        with self.assertRaisesRegex(SwitchError, "outward loading"):
            system.run(y * [1.0, -1.0, 1.0, 1.0], initial_sliding=mask, tangent=False)

    def test_singular_transfer_requires_no_inverse(self):
        launch, _, exact = scalar()
        phase = pi / 2
        first = launch.transfer(0.0, phase)
        last = launch.transfer(phase, tau)
        self.assertEqual(np.linalg.matrix_rank(first, tol=1e-10), 3)
        np.testing.assert_allclose(last @ first, exact, atol=1e-10, rtol=0)
        self.assertAlmostEqual(
            max(abs(np.linalg.eigvals(first @ last))), max(abs(np.linalg.eigvals(exact))), places=10
        )
        np.testing.assert_array_equal(launch.transfer(phase, phase), np.eye(4))
        with self.assertRaises(ValueError):
            launch.transfer(phase, 0.0)

    def test_phase_derivative_on_a_sliding_arc(self):
        launch, shot, _ = scalar()

        def point(theta):
            flow = launch.transfer(0.0, theta) @ launch.transfer(theta, tau)
            return launch.evaluate(theta, flow)

        t = 1.2
        step = 1e-5
        result = point(t)
        self.assertEqual(result.sliding, 1)
        fd = (point(t + step).gain - point(t - step).gain) / (2 * step)
        self.assertAlmostEqual(result.slope, fd, places=7)
        with self.assertRaisesRegex(SwitchError, "away from a switch"):
            launch.evaluate(shot.events[0][0], shot.period)
        for n in [4, 9]:
            with self.assertRaises(ValueError):
                launch.sweep(n)

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_phase_maximum_and_three_velocity_directions(self):
        model = study.ring.modes(2, 2)
        system, shot, _ = study.base.solve(model.nominal)
        paths = study.ring.arcs(system, shot)
        launch = study.Impulse(model, system, paths, study.base.HZ, 0)
        points = launch.sweep(32)
        gains = np.array([p.gain for p in points])
        np.testing.assert_allclose(gains[:16], gains[16:], atol=1e-9, rtol=0)
        self.assertLess(gains[0], 1.0)
        best = launch.refine(points)
        self.assertGreater(best.gain, gains.max())
        self.assertLess(abs(best.slope), 1e-8)
        self.assertAlmostEqual(best.phase, 1.03191, places=4)
        self.assertEqual(best.sliding, 8)
        check = study.audit(launch, best, newmark_steps=[2048])
        self.assertEqual((check["rank"], check["size"]), (16, 24))
        self.assertLess(check["nominal"], 1e-9)
        self.assertGreater(check["best"], 1.001)
        self.assertGreater(check["mode2"], 1.001)
        self.assertLess(check["drive"], 0.99)
        self.assertLess(check["error_2048"], 0.001)
        self.assertAlmostEqual(check["best"], check["newmark_2048"], places=5)
        with self.assertRaises(ValueError):
            study.audit(launch, best, step=0)
