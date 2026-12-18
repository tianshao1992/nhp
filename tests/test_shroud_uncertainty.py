"""共享参数不确定性 / Numerical checks on the tuned shroud examples, no downloads."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from examples.shroud.model import problem
from examples.shroud.response import contact, solve
from research.shroud.mesh import INPUTS, OUT

stochastic = import_module("examples.2007_stochastic_response.shroud")
robustness = import_module("examples.2009_response_robustness.shroud")
MESH = OUT / Path(INPUTS[8][0]).name


class QuadratureTests(unittest.TestCase):
    def test_positive_independent_inputs_have_prescribed_moments(self):
        mean = np.array([0.085, 0.30])
        points, weights = stochastic.quadrature(mean, 9)
        self.assertTrue((points > 0).all() and (weights > 0).all())
        self.assertAlmostEqual(weights.sum(), 1.0)
        np.testing.assert_allclose(weights @ points, mean, rtol=1e-12)
        centered = points - mean
        covariance = centered.T @ (weights[:, None] * centered)
        np.testing.assert_allclose(covariance, np.diag((stochastic.CV * mean) ** 2), atol=1e-15)


@unittest.skipUnless(
    MESH.is_file() and find_spec("skfem"), "Requires cached H8 mesh and scikit-fem"
)
class TunedUncertaintyTests(unittest.TestCase):
    def test_lift_off_increases_error_in_the_linearized_spread(self):
        smooth, _ = stochastic.moments(0.5, 5, stochastic.nominal(0.5))
        near, samples = stochastic.moments(0.085, 5, stochastic.nominal(0.085))
        self.assertAlmostEqual(smooth["mean_um"], 13.36700780, places=6)
        self.assertAlmostEqual(smooth["sd_um"], 0.11953614, places=6)
        self.assertLess(abs(smooth["sd_bias_percent"]), 3)
        self.assertAlmostEqual(near["sd_um"], 0.00950985, places=6)
        self.assertLess(near["sd_bias_percent"], -40)
        self.assertEqual({r["open_fraction"] > 0 for r in samples}, {True, False})

    def test_full_stick_removes_amplitude_sensitivity_to_the_friction_bound(self):
        # 粘着区阈值不起作用 / No slip at any quadrature node, no meaningful relative SD error.
        p = 5.0
        q, a, g = base = stochastic.nominal(p)
        summary, samples = stochastic.moments(p, 3, base)
        self.assertTrue(all(r["slip_fraction"] < 1e-12 for r in samples))
        self.assertIsNone(summary["sd_bias_percent"])
        np.testing.assert_allclose(g, 0, atol=1e-12)
        grad, hess = robustness.local(problem(p), stochastic.HZ, q)
        np.testing.assert_allclose(grad, 0, atol=1e-12)
        np.testing.assert_allclose(hess, 0, atol=1e-12)
        self.assertAlmostEqual(summary["mean_um"], a, places=9)

    def test_implicit_hessian_including_mixed_direction(self):
        hb = problem(1.15)
        q = solve(hb, 2690)
        self.assertGreater(contact(hb, q)["slip"], 0.5)
        g, h = robustness.local(hb, 2690, q)
        np.testing.assert_allclose(g, [-26.582812, -26.580806], rtol=1e-6)
        self.assertAlmostEqual(h[0, 1], 62.694724, places=4)
        rows = list(robustness.differences(2690, q, g, h))
        self.assertEqual(len(rows), 3)
        self.assertLess(max(r["scaled_second"] for r in rows), 1e-4)

    @unittest.skipUnless(find_spec("matplotlib"), "Existing paper helper imports Matplotlib")
    def test_largest_response_and_lowest_robustness_are_distinct(self):
        rows, samples, _ = robustness.calculate([2690.0, 2710.0])
        self.assertLess(rows[0]["nominal_um"], rows[1]["nominal_um"])
        self.assertLess(rows[0]["sampled_R"], rows[1]["sampled_R"])
        self.assertAlmostEqual(rows[0]["sampled_R"], 52.39276, places=4)
        self.assertLess(max(s["restart_relative_error"] for s in samples), 1e-7)
        self.assertTrue(all(r["quadratic_error_pct"] < r["linear_error_pct"] for r in rows))
