"""Check the full two-axis contact path, moving-grid products and rejected corrections."""

import unittest
from dataclasses import replace
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from nhp.forces.jenkins import Law
from nhp.forces.jenkins_tangent import TangentError
from nhp.harmonic import distributed
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import pairs, phasors


def mixed():
    # Nonreciprocal transfer, partial opening, permanent slip, stick and unequal areas.
    rng = np.random.default_rng(5)
    g = 0.02 * (rng.normal(size=(4, 9, 9)) + 1j * rng.normal(size=(4, 9, 9)))
    g[0] = g[0].real
    q = rng.normal(size=(3, 3, 7)) * 0.04
    q[:, 0, 1] = [0.25, 1.2, 0.13]
    q[:, 1, 1] = [1.8, 0.6, 0.03]
    q[:, 2, 2] = [0.93, 1.3, 0.04]
    return g, phasors(q).reshape(4, 9), np.array([0.2, 0.3, 0.5]), Law(1.1, 0.7, 0.85, 0.46, 32)


@unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
class WarpDistributedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import warp as wp

        from nhp.harmonic.warp_distributed import WarpJenkinsBalance

        cls.model = WarpJenkinsBalance
        cls.devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])

    def test_moving_phase_backtracking_and_closed_normal_products(self):
        for device in self.devices:
            with self.subTest(device=device):
                g = np.zeros((2, 3, 3))
                g[:, 0, 0] = 1.0
                free = np.zeros((2, 3))
                free[:, 0] = [-1.55, 0.6 / np.pi]
                eq = self.model(
                    g, free, [1.0], Law(1, 1, 1, 0, 32), grid=PhaseGrid(0), device=device
                )
                q = np.zeros(eq.shape)
                q[0, 0, :2] = [-1.0, 1.0]
                for tangent in (False, True):
                    result = eq.newton(phasors(q), with_tangent=tangent, limit=3)
                    orbit = result[0] if tangent else result
                    np.testing.assert_allclose(
                        orbit.displacement[:, 0], free / 2, atol=2e-12, rtol=0
                    )
                g = np.zeros((4, 3, 3))
                g[:, 0, 0] = 1.0
                eq = self.model(
                    g,
                    np.zeros((4, 3)),
                    [1.0],
                    Law(1, 1, 200, 0, 32),
                    grid=PhaseGrid(0),
                    device=device,
                )
                q = np.zeros(eq.shape, dtype=np.float32)
                q[0, 0, [1, 2, -2]] = [1e-9, 3.5e-10, 0.1]
                state = eq.linearize(q)
                for transpose, k in ((False, 2), (True, -1)):
                    v = np.zeros(eq.shape)
                    v[0, 0, k] = 1
                    op = state.jacobian.T if transpose else state.jacobian
                    np.testing.assert_allclose(op @ v.ravel(), 2 * v.ravel(), atol=2e-12, rtol=0)
                    np.testing.assert_allclose(
                        state.solve(v, transpose=transpose), v / 2, atol=2e-12, rtol=0
                    )

    def test_large_offset_does_not_hide_a_closed_normal_increment(self):
        g = np.zeros((2, 3, 3))
        g[0, 0, 0] = 1.0
        free = np.zeros((2, 3))
        free[0, 0] = 0.5
        q = pairs(free)
        for device in self.devices:
            for p, offset in ((2.0**54, None), (0.0, [2.0**54])):
                eq = self.model(
                    g, free, [1.0], Law(1, 1, p, 0, 32), device=device, preload_offset=offset
                )
                with self.assertRaisesRegex(ArithmeticError, "Newton residual"):
                    eq.newton(phasors(q), limit=0)
                state = eq.linearize(q)
                self.assertEqual(state.residual[0, 0, 0], 0.5)
                np.testing.assert_allclose(state.jacobian @ q.ravel(), 2 * q.ravel(), atol=1e-14)
                np.testing.assert_allclose(state.force_partials["preload"], 0, atol=1e-14)

    def test_uneven_preload_keeps_the_static_reference_and_cached_orbit(self):
        # Known DC equilibrium. The same approach leaves only the first patch closed.
        g = np.zeros((2, 6, 6))
        g[0, ::3, ::3] = [[0.125, 0.25], [-0.5, 0.0625]]
        free = np.zeros((2, 6))
        free[0, ::3] = [-1.4296875, -1.12890625]
        args = g, free, [0.25, 0.75], Law(1, 1, 1, 0, 32)
        q = np.zeros((2, 3, 3))
        q[:, 0, 0] = -1.25
        v = np.zeros_like(q)
        v[:, 0, 0] = [1, 2]
        bare = JenkinsBalance(*args)
        np.testing.assert_array_equal(bare.orbit(q).opened, [1, 1])
        self.assertGreater(np.max(abs(bare.residual(q))), 0.04)

        for device in self.devices:
            offset = np.array([0.75, -0.25])
            eq = self.model(*args, preload_offset=offset, device=device)
            offset[:] = 0
            orbit, lin = eq.newton(phasors(q), limit=0, with_tangent=True)
            self.assertIs(orbit, lin.orbit)
            self.assertIs(orbit.reaction, lin.reaction)
            self.assertFalse(orbit.preload_offset.flags.writeable)
            np.testing.assert_array_equal(orbit.opened, [0, 1])
            np.testing.assert_array_equal(orbit.contact_arcs(eq.law), [-1, 0])
            np.testing.assert_allclose(lin.reaction[0, :, 0], [-0.3125, -0.5625], atol=1e-14)
            np.testing.assert_allclose(lin.residual, 0, atol=1e-14)
            df = (lin.force_jacobian @ v.ravel()).reshape(q.shape)
            np.testing.assert_allclose(df[:, 0, 0], [0.25, 0], atol=1e-14)
            cols = lin.contributions(eq.reaction_dual(v))
            np.testing.assert_allclose(cols["preload"], [0, 0.28125], atol=1e-14)
            self.assertNotIn("mu", cols)
            self.assertLess(eq.mixed_step(q)[1], 1e-14)
        for bad in ([0], [0, np.nan], [-1.1, 0], [0, 1j]):
            with self.assertRaises(ValueError):
                self.model(*args, preload_offset=bad, device="cpu")

    def test_biased_moving_grid_checks_all_modes_and_parameter_duals(self):
        from research.cuda_fem.warp_modes import _models

        data = mixed()
        cpu = JenkinsBalance(*data, grid=PhaseGrid(2, 0.13), preload_offset=[0.08, -0.04, 0.02])
        target = cpu.newton()
        q = pairs(target.displacement.reshape(cpu.free.shape))
        v = np.random.default_rng(40).normal(size=q.shape)
        ref = cpu.linearize(q)
        for device in self.devices:
            for mode, eq in _models(cpu, device, True, scale=True).items():
                with self.subTest(device=device, mode=mode):
                    orbit, lin = eq.newton(initial=target.displacement, limit=0, with_tangent=True)
                    self.assertIs(orbit, lin.orbit)
                    np.testing.assert_array_equal(orbit.preload_offset, cpu.preload_offset)
                    np.testing.assert_array_equal(orbit.slipped, target.slipped)
                    np.testing.assert_allclose(orbit.opened, target.opened, atol=1e-12)
                    np.testing.assert_allclose(orbit.work, target.work, atol=1e-12)
                    replay = eq.grid.reaction(q, eq.area, eq.law, preload_offset=eq.preload_offset)
                    np.testing.assert_allclose(lin.reaction, replay, atol=1e-12, rtol=0)
                    for op, other in (
                        (lin.jacobian, ref.jacobian),
                        (lin.jacobian.T, ref.jacobian.T),
                    ):
                        np.testing.assert_allclose(op @ v.ravel(), other @ v.ravel(), atol=1e-11)
                    for key, terms in lin.contributions(eq.reaction_dual(v)).items():
                        self.assertAlmostEqual(
                            terms.sum(), -np.vdot(v, ref.partials[key]), places=11
                        )

    def test_existing_alias_cannot_split_device_and_host_transfers(self):
        for device in self.devices:
            with self.subTest(device=device):
                g, free, area, law = mixed()
                alias = g.view()
                g.flags.writeable = False
                q = pairs(free)
                v = np.random.default_rng(55).normal(size=q.shape)
                ref = JenkinsBalance(g.copy(), free, area, law).linearize(q)
                eq = self.model(g, free, area, law, device=device)
                lin = eq.linearize(q)
                free[:] = 0
                area[:] = area[::-1]
                alias[:] = 0
                np.testing.assert_allclose(eq.residual(q), ref.residual, atol=1e-12)
                for op in (lin.jacobian, lin._host.jacobian):
                    np.testing.assert_allclose(op @ v.ravel(), ref.jacobian @ v.ravel(), atol=1e-11)
                    np.testing.assert_allclose(
                        op.T @ v.ravel(), ref.jacobian.T @ v.ravel(), atol=1e-11
                    )
                for key, column in ref.partials.items():
                    np.testing.assert_allclose(lin.partials[key], column, atol=1e-12)

    def test_device_and_host_share_one_deferred_dictionary(self):
        data = mixed()
        q = pairs(data[1])
        eq = self.model(*data, device="cpu", grid=PhaseGrid(2, 0.13))
        with patch.object(
            distributed, "_parameter_columns", wraps=distributed._parameter_columns
        ) as build:
            state = eq.linearize(q)
            build.assert_not_called()
            self.assertIs(state.partials, state._host.partials)
            build.assert_called_once()

    def test_newton_and_replay(self):
        data = mixed()
        grid = PhaseGrid(2, 0.13)
        eq = JenkinsBalance(*data, grid=grid)
        target = eq.newton()
        for device in self.devices:
            test = self.model(*data, grid=grid, device=device)
            result = test.newton()
            self.assertGreater(result.opened[1], 0)
            self.assertTrue(result.slipped[0])
            self.assertFalse(result.slipped[2])
            np.testing.assert_allclose(result.displacement, target.displacement, atol=1e-10, rtol=0)
            np.testing.assert_allclose(result.work, target.work, atol=1e-10, rtol=0)
            q = pairs(result.displacement.reshape(eq.free.shape))
            np.testing.assert_allclose(
                grid.reaction(q, eq.area, eq.law), result.reaction, atol=2e-12, rtol=0
            )
            self.assertLess(np.max(abs(eq.residual(q))), 1e-10)
            with self.assertRaises(ArithmeticError):
                test.newton(limit=0)
            self.assertEqual(test.newton(result.displacement, limit=0).iterations, 0)

    def test_jacobian_transpose_and_linear_solves(self):
        data = mixed()
        q = pairs(data[1])
        x, y = np.random.default_rng(98).normal(size=(2, q.size))
        for device in self.devices:
            for grid in (PhaseGrid(None, 0.3), PhaseGrid(2, -0.19)):
                ref = JenkinsBalance(*data, grid=grid)
                a = ref.linearize(q)
                b = self.model(*data, grid=grid, device=device).linearize(q)
                np.testing.assert_allclose(a.residual, b.residual, atol=1e-13)
                dx = 1e-7 * x.reshape(q.shape)
                fd = (ref.residual(q + dx) - ref.residual(q - dx)) / (2e-7)
                np.testing.assert_allclose(b.jacobian @ x, fd.ravel(), atol=1e-8, rtol=1e-8)
                self.assertAlmostEqual(x @ (b.jacobian.T @ y), y @ (b.jacobian @ x), places=11)
                for transpose in (False, True):
                    op = a.jacobian.T if transpose else a.jacobian
                    rhs = y.reshape(q.shape)
                    z = b.solve(rhs, transpose=transpose)
                    self.assertLess(np.linalg.norm(op @ z.ravel() - y), 2e-10 * np.linalg.norm(y))
                    np.testing.assert_allclose(
                        z, a.solve(rhs, transpose=transpose), rtol=1e-8, atol=1e-9
                    )
                for key, partial in a.partials.items():
                    np.testing.assert_allclose(partial, b.partials[key], atol=1e-12)

    def test_true_defect_and_real_input(self):
        data = mixed()
        eq = self.model(*data, device="cpu")
        q = pairs(data[1])
        lin = eq.linearize(q)
        data[0][:] = 0
        self.assertGreater(np.linalg.norm(eq.g), 0)
        np.testing.assert_array_equal(lin.solve(np.zeros_like(q)), 0)
        for b in (q.ravel(), q * 1j, q * np.nan):
            with self.assertRaises(ValueError):
                lin.solve(b)
        with patch("nhp.harmonic.warp_distributed.gmres", return_value=(1, 0.0, 1e-10)):
            with self.assertRaisesRegex(ArithmeticError, "Unresolved"):
                lin.solve(q)

    def test_reject_chord_and_grazing(self):
        g = np.zeros((2, 3, 3))
        free = np.zeros((2, 3))
        law = Law(1.0, 1.0, 1.0, 1.0, 32)
        with self.assertRaisesRegex(ValueError, "return"):
            self.model(g, free, [1.0], replace(law, method="chord"), device="cpu")
        free[1, 0] = 1
        eq = self.model(g, free, [1.0], law, device="cpu")
        with self.assertRaises(TangentError):
            eq.linearize(pairs(free))
