"""高层分析的独立核验 / Check branch postprocessing against physical references."""

import unittest

import numpy as np

from nhp import (
    FrequencySweep,
    HarmonicBalance,
    HarmonicLoad,
    HBConfig,
    Model,
    ParameterSweep,
    Sensitivity,
    Stability,
)
from nhp.analysis.stability import StabilitySolver
from nhp.forces import Cubic, Friction
from nhp.loads import UnbalanceLoad


def oscillator(*, k=2, damping=0.4, method="analytic", force=None):
    return HarmonicBalance(
        Model(K=40, C=damping, M=1),
        HarmonicLoad((0,), sine=10),
        Cubic((0,), k=k) if force is None else force,
        HBConfig(harmonics=2, samples=32, derivatives=method),
    )


sweep = FrequencySweep(start=4, stop=4.2, arc_len=0.1, endpoints=True)


class AnalysisTests(unittest.TestCase):
    def test_hill_growth_of_linear_oscillator_and_selection_order(self):
        # m = 1, underdamped: Re λ = -c/2.
        for damping, status in [(0.4, "stable"), (0, "marginal"), (-0.4, "unstable")]:
            problem = oscillator(k=0, damping=damping)
            curve = sweep.solve(problem)
            result = Stability(tolerance=1e-7).solve(problem, curve, indices=(-1, 0))
            np.testing.assert_array_equal(result.indices, [len(curve.values) - 1, 0])
            np.testing.assert_allclose(result.growth, -damping / 2, atol=1e-11)
            np.testing.assert_array_equal(result.status, [status, status])

    def test_hill_rejects_friction_memory(self):
        friction = Friction((0,), kx=3, ky=1, n0=2, mu=0.3, a0=0)
        problem = oscillator(force=friction)
        with self.assertRaises(NotImplementedError):
            Stability().solve(problem, sweep.solve(problem), indices=0)

    def test_derivatives_match_recomputed_endpoints(self):
        def endpoints(k):
            problem = oscillator(k=k)
            curve = sweep.solve(problem)
            first = Sensitivity().solve(problem, curve, indices=[0, -1])
            self.assertIsNone(first.hessian)
            return curve.coefficients[[0, -1]], first.gradient["w"]

        step = 1e-3
        plus, dw_plus = endpoints(2 + step)
        minus, dw_minus = endpoints(2 - step)
        for method in ("analytic", "ad"):
            problem = oscillator(method=method)
            curve = sweep.solve(problem)
            analysis = Sensitivity(parameters=("k", "w"), second_order=True)
            result = analysis.solve(problem, curve, indices=[0, -1])
            np.testing.assert_allclose(result.gradient["k"], (plus - minus) / (2 * step), atol=1e-8)
            np.testing.assert_allclose(
                result.hessian["k", "w"], (dw_plus - dw_minus) / (2 * step), atol=1e-8
            )
            self.assertIs(result.hessian["k", "w"], result.hessian["w", "k"])
            self.assertEqual(problem.fn.k, 2)

    def test_parameter_state_is_local_to_each_point(self):
        problem = oscillator()
        curve = ParameterSweep(name="k", frequency=4, start=2, probe=2.1, stop=2.23).solve(problem)
        actual = Sensitivity().solve(problem, curve)
        for k, dw in zip(curve.values, actual.gradient["w"], strict=True):
            varied = problem.with_parameters(k=float(k))
            expected = Sensitivity().solve(varied, sweep.solve(varied), indices=0)
            np.testing.assert_allclose(dw, expected.gradient["w"][0], atol=1e-8)
        self.assertEqual(problem.fn.k, 2)

    def test_unbalance_changes_first_and_second_frequency_derivatives(self):
        problem = HarmonicBalance(
            Model(K=40, C=0.4, M=1),
            UnbalanceLoad((0,), sine=1),
            Cubic((0,), k=0),
            HBConfig(harmonics=2, samples=32, derivatives="analytic"),
        )
        curve = sweep.solve(problem)
        response = Sensitivity(second_order=True).solve(problem, curve)
        # Independent harmonic solution: a - ib = -iω² / (K - Mω² + iCω).
        w = curve.values
        z = 40 - w**2 + 0.4j * w
        dz = -2 * w + 0.4j
        x = -1j * w**2 / z
        dx = (-2j * w - dz * x) / z
        ddx = (-2j + 2 * x - 2 * dz * dx) / z
        for derivative, expected in [
            (response.gradient["w"], dx),
            (response.hessian["w", "w"], ddx),
        ]:
            np.testing.assert_allclose(
                derivative[:, 0, 2] - 1j * derivative[:, 0, 3], expected, atol=1e-10
            )

    def test_unbalance_hill_derivative_follows_the_nonlinear_branch(self):
        problem = HarmonicBalance(
            Model(K=40, C=0.4, M=1),
            UnbalanceLoad((0,), sine=1),
            Cubic((0,), k=2),
            HBConfig(harmonics=2, samples=32, derivatives="analytic"),
        )
        solver = StabilitySolver(problem)

        # 校正相邻频率的平衡点 / Compare the same positive-imaginary mode.
        def exponent(value):
            curve = FrequencySweep(start=value, stop=4.1, arc_len=0.1, endpoints=True).solve(
                problem
            )
            w, q = problem.scalar(value), problem.coefficients(curve.coefficients[0])
            modes, _ = solver.solve(w, q)
            i = np.argmax(modes[:, 1])
            return modes[i], solver.solve_sensitive(w, None, q, "w")[i]

        h = 1e-4
        plus, _ = exponent(4 + h)
        minus, _ = exponent(4 - h)
        _, derivative = exponent(4)
        np.testing.assert_allclose(derivative, (plus - minus) / (2 * h), atol=2e-7, rtol=1e-6)

    def test_invalid_inputs_leave_force_unchanged(self):
        problem = oscillator()
        curve = sweep.solve(problem)
        for name in ("unknown", "DOF", "X"):
            with self.assertRaises(ValueError):
                Sensitivity(parameters=("k", name)).solve(problem, curve)
        self.assertEqual(problem.fn.k, 2)
        with self.assertRaises(ValueError):
            Stability(tolerance=-1e-7)
        with self.assertRaises(ValueError):
            Sensitivity(parameters=("w", "w"))
        with self.assertRaises(ValueError):
            Stability().solve(problem, curve, indices=slice(0, 0))
