"""Sampling two continuous motions at the edges of each slip transition."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import tau

import numpy as np

from nhp.analysis.jenkins_cycle import SwitchError
from papers.geometry import MESH
from tests.test_jenkins_impulse import scalar

study = import_module("papers.2018_instability_boundary.jenkins_jumps")


class JumpTests(unittest.TestCase):
    def test_adaptive_steps_and_arbitrary_sampling_are_independent(self):
        launch, shot, _ = scalar()
        s = launch.system
        uniform = s.run(shot.initial, samples=16)
        grid = np.unique(np.r_[tau * np.arange(16) / 16, [t for t, _, _ in shot.events]])
        dense = s.run(shot.initial, trace_at=grid)
        self.assertEqual(dense.events, uniform.events)
        np.testing.assert_array_equal(dense.period, uniform.period)
        ix = np.searchsorted(grid, tau * np.arange(16) / 16)
        np.testing.assert_allclose(dense.trace[ix], uniform.trace, rtol=0, atol=1e-13)
        for t, j, on in shot.events:
            y = dense.trace[np.searchsorted(grid, t)]
            self.assertLess(abs(s._guard(j, not on)(t, y)), 1e-10)
        single = np.array([t for t, _, _ in shot.events], dtype=np.float32)
        a = s.run(shot.initial, trace_at=single)
        b = s.run(shot.initial, trace_at=single.astype(float))
        np.testing.assert_array_equal(a.trace, b.trace)
        for bad in [0.0, [], [-0.01], [tau], [np.nan], [1, 1], [0.2, 0.1], [1j], [[1.0]]]:
            with self.assertRaisesRegex(ValueError, "trace_at"):
                s.run(shot.initial, trace_at=bad)
        with self.assertRaisesRegex(ValueError, "trace_at"):
            s.run(shot.initial, samples=8, trace_at=grid)

    def test_scalar_entry_limits_from_both_kinds_of_section(self):
        launch, _, _ = scalar()
        for t in [0.0, 1.2]:
            case = study.Jumps(launch, t, [1.0])
            coarse = case.check(1e-3)
            fine = case.check(1e-5)
            self.assertEqual(fine["groups"], 2)
            self.assertEqual(fine["hits"], 0)
            self.assertLess(fine["point_error"], coarse["point_error"] / 90)
            self.assertLess(fine["time_error"], 1e-8)
            self.assertLess(fine["mean_error"], coarse["mean_error"] / 90)
            half = max(abs(case.before - case.after)) / 2
            for side in ["before_error", "after_error"]:
                self.assertLess(abs(fine[side] - half), 2e-5)
            self.assertAlmostEqual(fine["width"] / 2e-5, max(abs(case.slope)), places=7)
            self.assertLess(abs(fine["merged"] - case.jump.sum()), 2e-6)
            self.assertLess(abs(fine["change"] - case.change), 1e-8)
            for key in ["low", "high"]:
                self.assertLess(abs(fine[key] - case.change), 3e-6)
        with self.assertRaises(ValueError):
            study.Jumps(launch, 0.0, [1j])
        with self.assertRaises(ValueError):
            case.check(0.0)
        with self.assertRaises(SwitchError):
            case.check(2.0)

    def test_interval_union_prevents_double_counting(self):
        windows = np.array([[5, 9], [7, 8], [0, 2], [8, 11], [1, 3], [15, 16], [11, 12]])
        np.testing.assert_array_equal(study.union(windows), [[0, 3], [5, 12], [15, 16]])

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_h8_node_pairs_have_a_common_clock(self):
        impulse = study.budget.impulse
        model = impulse.ring.modes(2, 2)
        system, shot, _ = impulse.base.solve(model.nominal)
        paths = impulse.ring.arcs(system, shot)
        launch = impulse.Impulse(model, system, paths, impulse.base.HZ, 0)
        test = study.Jumps(launch, 1.0, np.eye(launch.n)[-1])
        self.assertEqual(len(test.jump), 16)
        unit = np.linalg.norm(test.state[system.n : 2 * system.n])
        coarse = test.check(1e-2 * unit)
        fine = test.check(1e-5 * unit)
        self.assertLess(coarse["groups"], 16)
        self.assertGreater(
            abs(coarse["naive"] - test.jump.sum()), abs(coarse["merged"] - test.jump.sum())
        )
        self.assertLess(fine["point_error"], coarse["point_error"] / 500)
        self.assertLess(fine["mean_error"], coarse["mean_error"] / 500)
        self.assertGreater(fine["after_error"], 0.1)
        self.assertLess(fine["time_error"], 1e-7)
        self.assertLess(abs(fine["change"] - test.change), 1e-8)
        self.assertGreater(fine["min_normal"], 2.0)
