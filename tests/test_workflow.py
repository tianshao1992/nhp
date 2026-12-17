"""面向用户的装配、扫参与追峰 / Public workflow regression tests."""

import unittest

import numpy as np
import torch

from demo.workflow import build
from nhp import (
    FrequencySweep,
    HarmonicBalance,
    HarmonicLoad,
    HBConfig,
    Model,
    NewtonSolver,
    ParameterGrid,
    ParameterSweep,
    PeakTrack,
)
from nhp.forces import Cubic, Gap


class WorkflowTests(unittest.TestCase):
    def test_same_model_and_load_bind_at_two_orders(self):
        model = Model(K=40, C=0.4, M=1)
        fl = HarmonicLoad((0,), sine=10, dc=1)
        fn = Cubic((0,), k=0)
        for h in (1, 4):
            p = HarmonicBalance(model, fl, fn, HBConfig(harmonics=h))
            x = NewtonSolver(p).solve_w_X(5)
            self.assertEqual(x.shape, (1, 2 * (h + 1)))
            self.assertAlmostEqual(x[0, 0].item(), 1 / 40)
            self.assertAlmostEqual(x[0, 2:4].norm().item(), 10 / np.hypot(15, 2))
        self.assertFalse(hasattr(model, "Nh"))
        self.assertFalse(hasattr(fl, "_coefficients"))

    def test_static_load_and_invalid_layouts(self):
        model = Model(K=2, C=0, M=1)
        law = Cubic((0,), k=0)
        p = HarmonicBalance(model, HarmonicLoad((0,), dc=3), law, HBConfig(0, 8))
        self.assertEqual(NewtonSolver(p).solve_w_X(1).tolist(), [[1.5, 0.0]])
        with self.assertRaises(ValueError):
            HarmonicBalance(model, HarmonicLoad((0,), sine=3), law, HBConfig(0, 8))
        for dofs in [(0, 0), (0.5,), (-1,), (1,)]:
            with self.assertRaises(ValueError):
                HarmonicLoad(dofs, sine=3).bind(2, 1)
            with self.assertRaises(ValueError):
                HarmonicBalance(model, HarmonicLoad((0,), sine=1), Cubic(dofs, k=0))
        with self.assertRaises(ValueError):
            HBConfig(harmonics=4, samples=8)

    def test_grid_is_independent_and_rejects_nonphysical_names(self):
        p = build()
        grid = ParameterGrid(g=[1, 1.5], k=(k for k in [2, 4]))
        cases = list(grid.cases(p))
        self.assertEqual([(c.fn.g, c.fn.k) for _, c in cases], [(1, 2), (1, 4), (1.5, 2), (1.5, 4)])
        self.assertEqual(len({id(c.aft) for _, c in cases}), 4)
        cases[0][1].fn.setfrom("k", 7)
        self.assertEqual((p.fn.k, cases[1][1].fn.k), (2, 4))
        for kwargs in ({}, {"k": []}, {"DOF": [0]}, {"invalid": [3]}, {"g": [np.nan]}):
            with self.assertRaises(ValueError):
                list(ParameterGrid(**kwargs).cases(p))
        with self.assertRaises(ValueError):
            HarmonicBalance(p.model, p.fl, Gap((0, 1), g=1, k=[1, 2])).with_parameters(k=4)

    def test_parameter_endpoints_and_global_amplitudes(self):
        p = build()
        curve = ParameterSweep("k", 6.4, 4, 3.8, 2, endpoints=True).solve(p)
        np.testing.assert_array_equal(curve.values[[0, -1]], [4, 2])
        self.assertEqual(curve.amplitude.shape[1], 1)
        self.assertEqual(curve.frequency, 6.4)
        expected = np.hypot(curve.coefficients[:, 0, 5], curve.coefficients[:, 0, 7])
        np.testing.assert_allclose(curve.harmonic_amplitude(1), expected)
        with self.assertRaises(ValueError):
            curve.harmonic_amplitude(2)
        self.assertEqual(p.fn.k, 2)
        self.assertFalse(torch.is_tensor(p.fn.k))

    def test_bidirectional_peak_track_and_case_isolation(self):
        for method in ("analytic", "ad"):
            p = build(method)
            peak = PeakTrack("k", 2, 2.2, 6.35, arc_len=0.15).solve(p)
            back = PeakTrack("k", 2.2, 2, 6.35, arc_len=0.15).solve(p)
            self.assertEqual((peak[-1].parameter, back[-1].parameter), (2.2, 2))
            self.assertAlmostEqual(peak[0].frequency.item(), 6.338814012, places=7)
            self.assertAlmostEqual(peak[0].amplitude, back[-1].amplitude, places=7)
            self.assertAlmostEqual(peak[-1].amplitude, back[0].amplitude, places=7)
            self.assertEqual(p.fn.k, 2)

    def test_grid_solves_independent_frequency_curves(self):
        problem = build()
        sweep = FrequencySweep(start=6.2, stop=6.24, arc_len=0.1, endpoints=True)
        results = list(ParameterGrid(k=[2, 4]).solve(problem, sweep))
        for params, curve in results:
            p = problem.with_parameters(**params)
            self.assertIsNone(curve.failure)
            np.testing.assert_allclose(
                curve.coefficients[-1], NewtonSolver(p).solve_w_X(6.24).numpy(), atol=1e-8
            )
        default = FrequencySweep(start=4, stop=4.01, endpoints=True).solve(problem)
        self.assertIsNone(default.failure)
        self.assertEqual(default.values[-1], 4.01)
