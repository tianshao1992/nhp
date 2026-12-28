"""Directional work integrals, missing projections, and a complex order pair."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import pi
from unittest.mock import patch

import numpy as np
from scipy.linalg import expm

from nhp.analysis.jenkins_cycle import SwitchError
from papers.geometry import MESH
from tests.test_jenkins_impulse import scalar

study = import_module("papers.2018_instability_boundary.jenkins_budget")


class BudgetTests(unittest.TestCase):
    def test_exact_impulse_and_switch_work(self):
        launch, shot, exact = scalar()
        first = shot.events[0][0]
        stick = np.array([[0.0, 1.0, 0.0], [-1.5, -0.08, -1.0], [0.0, 0.0, 0.0]])
        slide = np.array([[0.0, 1.0, 0.0], [-0.5, -0.08, 0.0], [0.0, -1.0, 0.0]])
        enter = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        a = expm(stick * first)[:, 1]
        b = expm(stick * (2 * first)) @ expm(slide * (pi - 2 * first)) @ enter @ a
        loss = -((a[0] + a[2]) ** 2) - (b[0] + b[2]) ** 2
        change = np.linalg.norm(launch.upper @ exact[:, 1]) ** 2 - 1
        jumps = []
        data = study.balance(launch, 0.0, [1.0], on_entry=lambda *event: jumps.append(event))
        np.testing.assert_allclose(
            [e[3] for e in jumps],
            [-((a[0] + a[2]) ** 2), -((b[0] + b[2]) ** 2)],
            atol=1e-11,
            rtol=0,
        )
        self.assertEqual(data.entries, 2)
        self.assertAlmostEqual(data.change, change, places=11)
        self.assertAlmostEqual(data.radial_loss, loss, places=11)
        self.assertAlmostEqual(data.damping, change - loss, places=11)
        self.assertEqual((data.radial_gain, data.rotation, data.feedback), (0.0, 0.0, 0.0))
        self.assertLess(data.worst_arc, 1e-11)
        self.assertLess(abs(data.residual), 1e-11)

    def test_jump_balance_detects_a_missing_projection(self):
        launch, shot, _ = scalar()
        with patch.object(launch.block, "entry", lambda *args: None):
            with self.assertRaisesRegex(SwitchError, "energy balance"):
                study.balance(launch, 0.0, [1.0])
        with self.assertRaisesRegex(SwitchError, "away from"):
            study.balance(launch, shot.events[1][0], [1.0])
        for x in [[], [1.0, 0.0], [0.0], [np.nan], [1.1]]:
            with self.assertRaises(ValueError):
                study.balance(launch, 0.0, x)
        for options in [{"steps": 0}, {"rtol": 1e-2}]:
            with self.assertRaises(ValueError):
                study.balance(launch, 0.0, [1.0], **options)

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_real_and_complex_pointwise_contact_work(self):
        impulse = study.impulse
        model = impulse.ring.modes(2, 2)
        system, shot, _ = impulse.base.solve(model.nominal)
        paths = impulse.ring.arcs(system, shot)
        hz = impulse.base.HZ
        for r in (0, 1):
            launch = impulse.Impulse(model, system, paths, hz, r)
            frozen = impulse.Impulse(model, system, paths, hz, r, frozen=True)
            phase = 1.0
            flow = launch.transfer(0.0, phase) @ launch.transfer(phase, 2 * pi)
            pulse = launch.evaluate(phase, flow)
            data = study.balance(launch, phase, pulse.velocity)
            self.assertEqual(data.entries, 16)
            self.assertLess(data.worst_arc, 1e-9)
            self.assertLess(abs(data.residual), 1e-9)
            self.assertAlmostEqual(data.change, pulse.gain**2 - 1, places=8)
            self.assertLess(data.damping, 0.0)
            self.assertLess(data.rotation, 0.0)
            self.assertLess(data.radial_loss, 0.0)
            self.assertGreater(data.radial_gain, 0.0)
            if r == 0:
                self.assertGreater(data.feedback, 0.08)
                self.assertGreater(data.change, 0.0)
            other = study.balance(frozen, phase, pulse.velocity)
            self.assertEqual((other.feedback, other.radial_gain), (0.0, 0.0))
            self.assertLess(other.change, 0.0)
