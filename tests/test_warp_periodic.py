"""Compare resident sliding histories with the original replay, including unreliable tangents."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from nhp.forces.jenkins import Law, _periodic
from nhp.forces.jenkins_tangent import TangentError, project, project_and_tangent
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import pairs
from tests.test_distributed_balance import problem


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class PeriodicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp

        from nhp.forces.warp_periodic import WarpPeriodic
        from nhp.harmonic.warp_distributed import WarpJenkinsBalance

        cls.model = WarpJenkinsBalance
        cls.backends = [WarpPeriodic("cpu")]
        if wp.is_cuda_available():
            cls.backends.append(WarpPeriodic("cuda:0"))

    def test_small_force_units_on_resident_and_open_paths(self):
        q = np.zeros((2, 3, 3))
        q[0, 1, 1] = q[0, 2, 2] = 2
        q[1] = [[-1, 1.1, 0.7], [0.15, 1.4, -0.7], [0.0, 0.1, 0.6]]
        ref = project_and_tangent(q, Law(1, 1, 2, 0.5, 16))
        s = 1e-12
        law = Law(s, s, 2 * s, 0.5, 16)
        for backend in self.backends:
            before = backend.fallbacks
            for evaluate in (project, project_and_tangent):
                f, opened, slipped, defect, *jac = evaluate(q * s, law, backend=backend)
                np.testing.assert_allclose(f / s, ref[0], rtol=0, atol=2e-10)
                np.testing.assert_allclose(opened, ref[1], atol=1e-12)
                np.testing.assert_array_equal(slipped, ref[2])
                self.assertLess(max(defect / s), 2e-10)
                if jac:
                    np.testing.assert_allclose(jac[0], ref[-1], rtol=0, atol=2e-9)
            self.assertEqual(backend.fallbacks, before)

    def test_bias_free_tangential_motion_on_device(self):
        q = np.zeros((2, 3, 3))
        q[:, 1, 1] = q[0, 2, 2] = 2
        q[1, 0, :2] = [-2, 2]
        law = Law(1, 1, 2, 0.5, 4)
        ref = project_and_tangent(q, law)
        q[:, 1, 0] = 2.0**54
        for backend in self.backends:
            before = backend.fallbacks
            result = project_and_tangent(q, law, backend=backend)
            self.assertEqual(backend.fallbacks, before)
            for a, b in zip(result, ref):
                np.testing.assert_allclose(a, b, atol=2e-10, rtol=0)

    def test_circular_path_and_weak_contraction(self):
        # Unit friction disk. Last trajectory needs the certified two-contact seed.
        for m in (32, 128, 256):
            q = np.zeros((3, 3, 7))
            q[:, 1, 1] = [1.2, 1.7, 1 + 6e-5]
            q[:2, 2, 2] = q[:2, 1, 1]
            q[2, 2, 0] = 5e-4
            law = Law(1, 1, 1, 1, m)
            reference = project_and_tangent(q, law)
            phi = np.arccos(np.cos(np.pi / m) / q[:2, 1, 1]) - np.pi / m
            for backend in self.backends:
                before = backend.fallbacks
                f, opened, slip, defect, jac = project_and_tangent(q, law, backend=backend)
                np.testing.assert_allclose(f[:2, 1, 1], np.cos(phi), atol=2e-10, rtol=0)
                np.testing.assert_allclose(f[2, 2], 0, atol=1e-13)
                np.testing.assert_allclose(f, reference[0], atol=2e-10, rtol=0)
                np.testing.assert_allclose(project(q, law, backend=backend)[0], f, atol=1e-13)
                np.testing.assert_allclose(jac, reference[-1], atol=2e-9, rtol=1e-9)
                np.testing.assert_array_equal(opened, 0)
                np.testing.assert_array_equal(slip, True)
                self.assertLess(np.max(defect), 1e-10)
                self.assertEqual(backend.fallbacks, before)

    def test_unclosed_batch_is_replayed_and_switch_is_rejected(self):
        law = Law(1, 1, 1, 1, 64)
        q = np.zeros((2, 3, 3))
        q[:, 1, 1] = [1.8, 1.7]
        q[:, 2, 2] = [1.3, 1.6]
        expected = project_and_tangent(q, law)
        for backend in self.backends:
            # Force the second batch to request replay after the first was accepted.
            first = backend.full_period

            def replay(e, *args):
                if e[0, 0, 0] < 1.75:
                    return None
                return first(e, *args)

            with (
                patch.object(backend, "full_period", side_effect=replay) as call,
                patch(
                    "nhp.forces.jenkins_tangent._batches",
                    side_effect=lambda n, *args: [slice(0, 1), slice(1, 2)] if n else [],
                ),
                patch("nhp.forces.jenkins_tangent._periodic", wraps=_periodic) as original,
            ):
                # The same batching function also sees the empty set of open windows.
                answer = project_and_tangent(q, law, backend=backend)
                self.assertEqual(call.call_count, 2)
                original.assert_called_once()
            np.testing.assert_allclose(answer[0], expected[0], atol=1e-10)
            np.testing.assert_allclose(answer[-1], expected[-1], atol=1e-9)
            switch = q.copy()
            switch[0, 1, 1], switch[0, 2, 2] = 1, 0
            with self.assertRaises(TangentError):
                project_and_tangent(switch, law, backend=backend)

    def test_moving_grid_combines_tiled_products_and_resident_contact(self):
        data = problem()
        grid = PhaseGrid(2, -0.19)
        cpu = JenkinsBalance(*data, grid=grid)
        expected = cpu.newton()
        q = pairs(data[1])
        ref = cpu.linearize(q)
        b = np.random.default_rng(98).normal(size=q.shape)
        for backend in self.backends:
            eq = self.model(*data, grid=grid, device=backend.device, resident=True, tiled=True)
            orbit = eq.newton()
            np.testing.assert_allclose(
                orbit.displacement, expected.displacement, atol=1e-10, rtol=0
            )
            np.testing.assert_allclose(orbit.opened, expected.opened, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(orbit.slipped, expected.slipped)
            self.assertEqual(eq.closure_fallbacks, 0)
            lin = eq.linearize(q)
            for key, p in ref.partials.items():
                np.testing.assert_allclose(lin.partials[key], p, atol=1e-10, rtol=1e-9)
            for transpose in (False, True):
                op = ref.jacobian.T if transpose else ref.jacobian
                for scale in (1e-175, 1.0, 1e160):
                    x = lin.solve(b * scale, transpose=transpose)
                    actual = op @ (x.ravel() / scale)
                    self.assertLess(np.linalg.norm(actual - b.ravel()), 2e-10 * np.linalg.norm(b))
        with self.assertRaises(ValueError):
            self.model(*data, device="cpu", resident="off")
