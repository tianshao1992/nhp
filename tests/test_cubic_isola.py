"""The Wang §4.1 isola, its connected counterexample and a separate root count."""

import unittest
from math import tau

import numpy as np
import torch

from demo.cubic_isola import build, relative, turning_points, waveform
from demo.cubic_multistart import search
from demo.verify_cubic_folds import fold_frequencies
from nhp import CubicSearch, FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.analysis.sensitivity import SensitivitySolver
from nhp.forces import CoupledCubic, Cubic


class CubicIsolaTests(unittest.TestCase):
    def test_fold_count_independent_of_frequency_grid(self):
        count, exact = fold_frequencies()
        self.assertEqual(count, 4)
        searcher = CubicSearch(build())
        folds = searcher.folds(np.linspace(10, 100, 181) * tau)
        np.testing.assert_allclose(folds / tau, exact, rtol=0, atol=1e-9)
        for w in folds:
            self.assertEqual(len(searcher.roots(w)), 2)  # tangent counted once
        self.assertEqual(
            [len(searcher.roots(tau * f)) for f in (60, 70, 75, 80, 90)], [1, 3, 1, 3, 1]
        )

    def test_singular_linear_attachment_keeps_physical_dc_and_sensitivity(self):
        p = build()
        w = p.scalar(70 * tau)
        searcher = CubicSearch(p)
        q = searcher.seeds(w)[0]
        residual, j = p.equilibrium(q, w, True)
        self.assertLess(residual.abs().max(), 1e-9)
        torch.testing.assert_close(p.matrix(w)[0, :4, :4], p.model.K)
        self.assertEqual(torch.linalg.matrix_rank(j[0]).item(), p.size)
        derivative = SensitivitySolver(p).solve1(w, q, "w")
        fd = (searcher.seeds(w + 1e-4)[0] - searcher.seeds(w - 1e-4)[0]) / 2e-4
        torch.testing.assert_close(derivative, fd, atol=1e-14, rtol=1e-7)

    def test_loop_and_connected_triple_crossing(self):
        p = build()
        s = CubicSearch(p)
        options = dict(arc_len=0.06, weight_w=1 / (10 * tau), endpoints=True)
        main = FrequencySweep(90 * tau, 60 * tau, weight=1e4, **options).solve(
            p, initial=s.seeds(90 * tau)[0]
        )
        self.assertIsNone(main.failure)
        self.assertEqual(len(main.crossings(p, 80 * tau)), 3)
        self.assertFalse(s.uncovered(80 * tau, [main]))
        missed = s.uncovered(70 * tau, [main])
        self.assertEqual(len(missed), 2)
        loop = FrequencySweep(70 * tau, 60 * tau, weight=1e5, **options).solve_loop(
            p, initial=missed[0]
        )
        self.assertIsNone(loop.failure)
        self.assertEqual(loop.values[-1], loop.values[0])
        np.testing.assert_allclose(loop.coefficients[-1], loop.coefficients[0], atol=1e-13)
        self.assertEqual(len(loop.crossings(p, 70 * tau)), 2)
        self.assertFalse(s.uncovered(70 * tau, [main, loop]))
        np.testing.assert_allclose(turning_points(p, loop), [63.486048702, 73.882546680], atol=1e-8)

    def test_open_curve_does_not_claim_closure(self):
        p = build()
        sweep = FrequencySweep(
            70 * tau, 71 * tau, arc_len=0.05, weight=1e4, weight_w=1 / (10 * tau)
        )
        with self.assertWarnsRegex(RuntimeWarning, "guard"):
            curve = sweep.solve_loop(p, initial=CubicSearch(p).seeds(70 * tau)[-1])
        self.assertIsNotNone(curve.failure)
        self.assertNotEqual(curve.values[0], curve.values[-1])

    def test_ten_harmonics_and_independent_lm(self):
        solutions = search(10)
        self.assertEqual(len(solutions), 3)
        for mode in ("analytic", "ad"):
            p = build(10, mode)
            roots = CubicSearch(p).roots(70 * tau)
            for q, (other, err, hits) in zip(roots, solutions, strict=True):
                torch.testing.assert_close(q, other, rtol=1e-8, atol=1e-13)
                self.assertLess(err, 1e-8)
                self.assertGreater(hits, 0)
            amp = np.abs(relative(np.vstack(roots))[:, 1]) * 1e6
            np.testing.assert_allclose(amp, [17.2223519, 29.2318689, 44.1376112], rtol=1e-7)
        (state,) = CubicSearch(build(10)).roots(39 * tau)
        r = relative(state.numpy())[0]
        np.testing.assert_allclose(
            abs(r[3::2] / r[1]), [0.20089053, 0.21402821, 0.02463860, 0.01489736], atol=1e-7
        )
        self.assertAlmostEqual(np.max(abs(waveform(r))) * 1e6, 71.5373, places=3)

    def test_grounded_spring_and_rejected_inputs(self):
        p = HarmonicBalance(Model(K=1, C=0.1, M=1), HarmonicLoad((0,), cosine=0.3), Cubic((0,), 1))
        s = CubicSearch(p)
        for q in s.seeds(1.4):
            self.assertLess(p.equilibrium(q, p.scalar(1.4), False)[0][:, :4].abs().max(), 1e-12)
        with self.assertRaises(ValueError):
            s.folds([2, 1])
        coupled = build()
        for load, force, config in [
            (HarmonicLoad((0,), dc=1), coupled.fn, HBConfig()),
            (coupled.fl, CoupledCubic((2, 3), k=(1, 2)), HBConfig()),
            (coupled.fl, coupled.fn, HBConfig(3, 12)),
        ]:
            with self.assertRaises(ValueError):
                CubicSearch(HarmonicBalance(coupled.model, load, force, config)).seeds(tau)
