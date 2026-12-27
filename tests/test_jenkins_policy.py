"""Same-operator solver selection with deterministic timings and a physical replay."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.linalg import norm

from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import phasors
from nhp.harmonic.jenkins_policy import JenkinsPolicy


class JenkinsPolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = JenkinsPolicy()
        self.b = np.array([[[1.0], [0.5], [-0.1]]])
        self.a = np.array([[2.0, -1.0, 0.2], [0.0, 1.0, 1.0], [0.7, 0.0, 1.0]])
        self.host = SimpleNamespace(jacobian=self.a, residual=self.b, solve=self.solver("cpu"))
        self.warp = self.solver("warp")
        self.calls = []
        self.ns = 0
        self.enterContext(patch("nhp.harmonic.jenkins_policy.perf_counter_ns", lambda: self.ns))

    def solver(self, name):
        def solve(rhs, *, transpose, rtol):
            self.calls.append(name)
            # Discard the first CPU call. On the next pair a single outlier
            # should have no effect on the median.
            cpu_us = 9_500 if transpose else 5_000
            if len(self.calls) in (1, 4):
                cpu_us = 100_000
            self.ns += 1_000 * (cpu_us if name == "cpu" else 10_000)
            matrix = self.a.T if transpose else self.a
            return np.linalg.solve(matrix, rhs.ravel()).reshape(rhs.shape)

        return solve

    def test_warmup_alternation_median_margin_and_reuse(self):
        self.policy.solve(self.host, self.warp, self.b)
        self.assertEqual(self.calls, ["cpu", "warp", "warp", "cpu"] * 2)
        first = self.policy.choices[False]
        self.assertEqual((first.backend, first.cpu_ms, first.warp_ms), ("cpu", 5, 10))
        # A 5% CPU lead is inside the configured 10% noise band.
        self.policy.solve(self.host, self.warp, self.b, transpose=True)
        self.assertEqual(self.policy.choices[True].backend, "warp")
        self.calls.clear()
        self.a[0, 0] += 1.0
        for tr in (False, True):
            x = self.policy.solve(self.host, self.warp, -self.b, transpose=tr)
            np.testing.assert_allclose((self.a.T if tr else self.a) @ x.ravel(), -self.b.ravel())
        self.assertEqual(self.calls, ["cpu", "warp"])
        self.policy.solve(self.host, self.warp, self.b, rtol=1e-8)
        self.assertEqual(len(self.calls), 10)
        self.assertEqual(self.policy.choices[False].rtol, 1e-8)
        self.assertEqual(self.policy.choices[True].rtol, 1e-10)
        self.policy.reset()
        self.assertFalse(self.policy.choices)

    def test_bad_solve_cached_failure_and_double_failure(self):
        cpu = self.host.solve
        self.host.solve = lambda rhs, **kw: rhs  # Wrong even though finite.
        self.policy.solve(self.host, self.warp, self.b)
        selected = self.policy.choices[False]
        self.assertIsNone(selected.cpu_ms)
        self.assertEqual(selected.backend, "warp")
        self.assertIn("residual", selected.failures[0])
        self.host.solve = cpu

        def broken(rhs, **kw):
            return rhs * np.nan

        self.policy.solve(self.host, broken, self.b)
        self.assertEqual(self.policy.choices[False].backend, "cpu")
        self.assertIn("Nonfinite", self.policy.choices[False].failures[0])
        self.host.solve = broken
        with self.assertRaisesRegex(ArithmeticError, "No verified"):
            self.policy.solve(self.host, broken, self.b)
        self.assertFalse(self.policy.choices)

    def test_invalid_data_zero_and_isolation(self):
        for option in (dict(repeat=0), dict(repeat=True), dict(margin=1), dict(margin=np.nan)):
            with self.assertRaises(ValueError):
                JenkinsPolicy(**option)
        self.policy.bind(self)
        self.policy.reset()
        with self.assertRaisesRegex(ValueError, "separate"):
            self.policy.bind(self.host)
        for b in (self.b.ravel(), self.b * 1j, self.b * np.nan, self.b * 1e-315):
            with self.assertRaises(ValueError):
                self.policy.solve(self.host, self.warp, b)
        for kwargs in (dict(transpose="false"), dict(rtol=0), dict(rtol=np.nan)):
            with self.assertRaises(ValueError):
                self.policy.solve(self.host, self.warp, self.b, **kwargs)
        x = self.policy.solve(self.host, self.warp, self.b * 0)
        np.testing.assert_array_equal(x, 0)
        self.assertFalse(self.calls)
        self.assertFalse(self.policy.choices)

    def test_invalid_clock_and_unrelated_errors(self):
        with patch("nhp.harmonic.jenkins_policy.perf_counter_ns", return_value=1):
            with self.assertRaisesRegex(ArithmeticError, "Invalid timing"):
                self.policy.solve(self.host, self.warp, self.b)
        with patch.object(self.host, "solve", side_effect=RuntimeError("unavailable")):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                self.policy.solve(self.host, self.warp, self.b)


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class WarpPolicyTests(unittest.TestCase):
    def test_newton_adjoint_and_rhs_scale(self):
        import warp as wp

        from nhp.harmonic.warp_distributed import WarpJenkinsBalance

        rng = np.random.default_rng(71)
        g = 0.014 * (rng.normal(size=(3, 6, 6)) + 1j * rng.normal(size=(3, 6, 6)))
        g[0] = g[0].real
        q = rng.normal(size=(2, 3, 5)) * 0.02
        q[:, 0, 1], q[:, 1, 1], q[:, 2, 2] = [0.2, 1.2], [1.62, 0.8], [0.9, 0.7]
        data = g, phasors(q).reshape(3, 6), [0.42, 0.58], Law(1.1, 0.7, 0.85, 0.46, 32)
        grid = PhaseGrid(2, -0.19)
        host = JenkinsBalance(*data, grid=grid)
        orbit = host.newton()
        jac = host.linearize(q).jacobian
        rhs = rng.normal(size=q.shape)
        for device in ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else []):
            policy = JenkinsPolicy(repeat=1)
            model = WarpJenkinsBalance(*data, grid=grid, device=device, policy=policy)
            trial = model.newton()
            np.testing.assert_allclose(trial.displacement, orbit.displacement, atol=1e-10, rtol=0)
            self.assertEqual(set(policy.choices), {False})
            tangent = model.linearize(q)
            for tr in (False, True):
                op = jac.T if tr else jac
                for scale in (1.0, 1e-175, 1e160):
                    b = rhs * scale
                    x = tangent.solve(b, transpose=tr)
                    error = norm(op @ x.ravel() - b.ravel()) / norm(b.ravel())
                    self.assertLessEqual(error, 2e-10)
                self.assertFalse(policy.choices[tr].failures)
