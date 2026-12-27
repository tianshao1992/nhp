"""EO4 分布式多解 / Phase continuation and fold checks with a known scalar normal form."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np

from nhp.forces.jenkins_tangent import TangentError
from papers.geometry import MESH

branch = import_module("papers.2018_instability_boundary.distributed_folds")


class Quadratic:
    """X=1, f=10−(Y−1)². Fixed-frequency Newton is singular at phase π/4."""

    surf = SimpleNamespace(area=np.array([1.0]))

    def balance(self, hz):
        def equations(q):
            y = q[0, 0, 2]
            residual = q.copy()
            residual[0, 0, 1:] = q[0, 0, 1] - 1, (y - 1) ** 2 + hz - 10
            jac = np.eye(q.size)
            jac[2, 2] = 2 * (y - 1)
            return SimpleNamespace(residual=residual, jacobian=jac, reaction=None)

        return SimpleNamespace(linearize=equations)

    def slope(self, hz, force):
        return np.eye(9)[2]


class PhaseContinuationTests(unittest.TestCase):
    def test_crosses_singular_fixed_frequency_section(self):
        q = np.zeros((1, 3, 3))
        q[0, 0, 1:] = [1.0, 0.8]
        model = Quadratic()
        left = branch.correct(model, 9.96, q, np.arctan(0.8))
        right = left.advance(model, np.arctan(1.2))
        self.assertAlmostEqual(left.hz, right.hz, places=10)
        (turn,) = branch.events(model, [left, right], lambda p: p.tangent[-1])
        self.assertAlmostEqual(turn.hz, 10.0)
        self.assertAlmostEqual(turn.phase, np.pi / 4)
        self.assertAlmostEqual(turn.amplitude, np.sqrt(2))
        self.assertAlmostEqual(turn.rate, np.sqrt(2))
        self.assertLess(abs(turn.tangent[-1]), 1e-8)

    def test_rejects_opposite_phase(self):
        q = np.zeros((1, 3, 3))
        q[0, 0, 1:] = 1.0
        with self.assertRaisesRegex(ArithmeticError, "opposite phase"):
            branch.correct(Quadratic(), 10.0, q, -3 * np.pi / 4)

    def test_switch_retries_do_not_hide_persistent_failure(self):
        q = np.zeros((1, 3, 3))
        q[0, 0, 1:] = 1.0
        point = branch.correct(Quadratic(), 10.0, q, np.pi / 4)

        def step(model, target):
            if target > point.phase + 0.15:
                raise TangentError("switch")
            return point.advance(model, target)

        trial = SimpleNamespace(phase=point.phase, advance=step)
        actual = branch.proceed(Quadratic(), trial, 0.2)
        self.assertEqual(actual.retries, 1)
        self.assertAlmostEqual(actual.phase, point.phase + 0.1)
        with self.assertRaisesRegex(TangentError, "switch"):
            branch.proceed(Quadratic(), trial, 20.0)

    @unittest.skipUnless(MESH.is_file() and find_spec("skfem"), "cached H8 mesh and scikit-fem")
    def test_h8_three_solutions_two_folds_one_peak(self):
        rows = branch.study(1, "scipy", [3, 5], 64)
        np.testing.assert_allclose(
            [r["normal_um"] for r in rows["roots"] if r["H"] == 3],
            [1.44993, 4.92611, 24.81496],
            atol=1e-4,
        )
        self.assertLess(max(r["phase_delta_um"] for r in rows["roots"]), 1e-6)
        self.assertGreater(max(r["truncated_delta_um"] for r in rows["roots"]), 1e-3)
        upper, lower, peak = [r for r in rows["turns"] if r["H"] == 3]
        self.assertLess(lower["Hz"], peak["Hz"])
        self.assertLess(peak["Hz"], upper["Hz"])
        self.assertLess(peak["lag_deg"], 89.95)
        self.assertLess(peak["Hz"], peak["quadrature_Hz"])
        self.assertGreater(peak["normal_um"], peak["quadrature_um"])
        self.assertGreater(upper["sensitivity"], 400)
        self.assertLess(peak["sensitivity"], 0)
        for turn in (lower, upper):
            self.assertLess(turn["Jv_ratio"], 1e-8)
            self.assertGreater(turn["predictor_residual_um"], turn["jump_um"])
        for row in rows["turns"] + rows["roots"]:
            self.assertLess(row["jump_um"], 2e-9)
            self.assertLess(row["balance_uJ"], 1e-6)
