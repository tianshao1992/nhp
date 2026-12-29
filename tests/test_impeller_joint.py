"""Explicit annulus and event projection for a small inclined contact."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from math import tau

import numpy as np

from nhp.fem.cyclic import blocks, ring
from nhp.forces import Friction
from research.mistuning import impeller_joint as joint
from tests.test_wave_mistuning import model


class JointTests(unittest.TestCase):
    def test_contact_can_disappear_within_motion_and_force_tolerances(self):
        law = Friction((0, 1), 1.0, 5e6, 0.0, 0.3, integration="event")
        q = np.array([[0.0, -1e-9], [0.0, 1.001e-9]])
        recovered = q.copy()
        recovered[1, 1] = 0.0
        self.assertLess(abs(q - recovered).max(), 1e-7)
        self.assertLess(law.ky * q[:, 1].sum(), 1e-5)
        with self.assertRaisesRegex(ArithmeticError, "history"):
            joint.check_history(law, q, recovered)
        joint.check_history(law, q, q)

    def test_event_grid_allows_large_orders(self):
        self.assertEqual(joint.configuration(23, "ad").samples, 256)
        self.assertGreater(joint.configuration(128, "analytic").samples, 256)

    def test_all_stick_limit_includes_static_coupling(self):
        static = np.array([[0.08, 0.03], [0.03, 0.09]])
        dynamic = np.array([[0.2 - 0.1j, 0.04], [0.04, 0.3 - 0.2j]])
        g = np.array([[0.0, 0.0], [1.0, 0.8 - 0.3j]], complex)
        ports = joint.Ports(
            1.0, np.zeros(1), np.eye(2), g * 1e-6, np.stack([static, dynamic]) * 1e-6
        )
        p, bias, q0, q1 = joint.permanent_stick(ports)
        self.assertGreater(abs(q0[1]), 1e-4)
        for sign in (1, -1):
            self.assertAlmostEqual(
                sign * bias + abs(sign * q1[0] - 0.3 * 5 * q1[1]), 0.3 * (p + 5 * q0[1])
            )
        law = Friction((0, 1), 1.0, 5.0, p + 0.1, 0.3, integration="event")
        q, r, _ = ports.solve(law, 1)
        np.testing.assert_allclose(q, np.stack([q0, q1]), atol=1e-8)
        self.assertAlmostEqual(r[0, 0].real, bias)
        self.assertAlmostEqual(joint.normal_minimum(law, q), p + 0.1 + 5 * (q0[1] - abs(q1[1])))
        with self.assertRaises(ValueError):
            joint.permanent_stick(ports, mu=0.0)
        ports.free[0, 1] = 1
        with self.assertRaises(ValueError):
            joint.permanent_stick(ports)

    def test_nearby_closure_and_stick_need_a_scaled_probe(self):
        # Independent axes, g=(2ia,6a), unit compliance. Full stick gives q=(ia,a).
        a = 1e-4
        ports = joint.Ports(
            1.0,
            np.zeros(1),
            np.eye(2),
            1e-6 * a * np.array([[0.0, 0.0], [2j, 6.0]]),
            1e-6 * np.stack([np.eye(2), np.eye(2)]),
        )
        values = joint.support_limits(ports, 1)
        self.assertAlmostEqual(values["closing"], 5 * a, delta=1e-7)
        self.assertAlmostEqual(values["stick"], np.hypot(1.0, 1.5) * a / 0.3, delta=1e-10)
        self.assertLess(values["step"], values["stick"] - values["closing"])
        self.assertGreater(values["slip_below"], 0)
        self.assertEqual(values["slip_above"], 0)
        ports.free[:] = 0
        with self.assertRaisesRegex(ArithmeticError, "No opening"):
            joint.support_limits(ports, 1)

    def test_reject_exchanged_cached_harmonics(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as folder:
            path = Path(folder)
            data = {"waves": np.eye(2), "g": np.zeros(2)}
            joint.save_field(path, 2963.0, 2, data, solver="scipy", paired=True)
            np.testing.assert_array_equal(joint.field(path, 2963.0, 2)[0], data["waves"])
            (path / "h2.npz").rename(path / "h3.npz")
            with self.assertRaisesRegex(ValueError, "harmonic"):
                joint.field(path, 2963.0, 3)

    def test_explicit_cyclic_mass_and_joint(self):
        part = model()
        part.k = part.k * 1e6
        part.m = part.m * 1e-2
        part.force = np.array([2e4, -1e4, 4e3])
        n = 5
        mass = np.array([0.001, 0, 0.003, 0, 0])
        rows = np.array([[1.0, 0, 0], [0, 0.8, 0.6]])
        hz = 320.0
        with redirect_stdout(StringIO()):
            fields = [
                joint.wave_fields(part, rows, n, tau * hz * h, "scipy", driven=h == 1)
                for h in range(4)
            ]
        with redirect_stdout(StringIO()):
            for h, paired in enumerate(fields):
                separate = joint.wave_fields(
                    part, rows, n, tau * hz * h, "scipy", driven=h == 1, paired=False
                )
                for key in ("unit", "waves", "g", "base"):
                    np.testing.assert_allclose(paired[key], separate[key], atol=1e-14, rtol=1e-10)
        sources = [(v["waves"], v["g"]) for v in fields]
        ports = joint.Ports.from_fields(sources, hz, mass)
        k, m = [ring(*blocks(a, part.t0, part.t1), n).toarray() for a in (part.k, part.m)]
        force = joint.PRESSURE_SCALE * part.assemble(np.tile(part.force[:, None], n)).T.ravel()
        obs = np.empty((2 * n, len(k)))
        for j in range(n):
            for a, row in enumerate(rows):
                v = np.zeros((3, n))
                v[:, j] = row
                obs[2 * j + a] = part.assemble(v).T.ravel()
        m += obs[::2].T @ (mass[:, None] * obs[::2])
        for h in range(4):
            d = (1 + 1j * joint.LOSS if h else 1) * k - (tau * hz * h) ** 2 * m
            ref = obs @ np.linalg.solve(d, obs.T @ ports.p.T)
            np.testing.assert_allclose(ports.flex[h], ref, rtol=1e-9, atol=1e-17)
            np.testing.assert_allclose(
                ports.free[h], obs @ np.linalg.solve(d, force * (h == 1)), atol=1e-16
            )
        law = Friction((0, 1), 1.0, 5.0, 0.3, 0.3, integration="event")
        a = ports.solve(law, 3)
        b = ports.solve(law, 3, method="ad")
        for left, right in zip(a, b, strict=True):
            np.testing.assert_allclose(left, right, atol=1e-8)
        opened, work = joint.diagnostics(law, *a[:2])
        self.assertTrue(0 < opened < 1)
        self.assertGreater(work, 0)
        coarse, _ = joint.sampled_check(law, *a[:2], 31)
        fine, tail = joint.sampled_check(law, *a[:2], 16384)
        self.assertLess(fine, coarse * 0.01)
        self.assertGreater(tail, 0.001)
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            joint.sampled_check(law, *a[:2], 6)
        residual, err, *_ = joint.verify(part, rows, ports, law, a, fields)
        self.assertLess(max(residual, err), 1e-8)
        q, r, y = a
        self.assertEqual(
            joint.verify(part, rows, ports, law, a, fields, original_motion=q)[0], residual
        )
        with self.assertRaisesRegex(ArithmeticError, "original contact"):
            joint.verify(part, rows, ports, law, a, fields, original_motion=q + 1e-5)
        for original in (q[1:], q * np.nan, q + 1j):
            with self.assertRaisesRegex(ValueError, "original contact"):
                joint.verify(part, rows, ports, law, a, fields, original_motion=original)
        bad = q.copy()
        bad[0, 1] += 10.0
        with self.assertRaisesRegex(ArithmeticError, "contact displacement"):
            joint.verify(part, rows, ports, law, (bad, r, y), fields)
        fields[1]["base"] = fields[1]["base"] * 0.8
        with self.assertRaises(ArithmeticError):
            joint.verify(part, rows, ports, law, a, fields)
        with self.assertRaises(ValueError):
            ports.solve(law, 4)
        with self.assertRaises(ValueError):
            joint.Ports.from_fields(sources, hz, -mass)

    def test_sampled_force_includes_dc_and_unpaired_nyquist(self):
        from unittest.mock import Mock

        import torch

        q = np.zeros((2, 2), complex)
        q[0, 0] = 0.3
        q[1, 1] = 1 + 2j
        clock = tau * np.arange(8) / 8
        y = np.array([0.3 + (-1.0) ** np.arange(8), np.cos(clock) - 2 * np.sin(clock)])
        force = Mock()
        force.get_f.return_value = torch.tensor(y)
        error, tail = joint.sampled_check(force, q, q, 8)
        self.assertLess(error, 1e-12)
        self.assertAlmostEqual(tail, 1 / np.sqrt(1 + 0.09 + 2.5))
        odd = tau * np.arange(9) / 9
        force.get_f.return_value = torch.tensor(
            np.array([0.3 + np.cos(4 * odd), np.cos(odd) - 2 * np.sin(odd)])
        )
        self.assertAlmostEqual(
            joint.sampled_check(force, q, q, 9)[1], 1 / np.sqrt(1 + 2 * (0.09 + 2.5))
        )
        q[0, 0] += 1j
        with self.assertRaises(ValueError):
            joint.sampled_check(force, q, q, 9)
        np.testing.assert_allclose(force.get_f.call_args.args[0][0], 0.3)
        np.testing.assert_allclose(
            force.get_f.call_args.args[0][1], np.cos(odd) - 2 * np.sin(odd), atol=1e-14
        )

    def test_mass_only_matches_scalar_port_and_even_wave_count(self):
        from research.mistuning.impeller_mass import response_at_ports

        part = model()
        n = 6
        rows = np.eye(3)[:2]
        with redirect_stdout(StringIO()):
            d = [
                joint.wave_fields(part, rows, n, tau * 0.35 * h, "scipy", driven=h == 1)
                for h in (0, 1)
            ]
            ref = joint.wave_fields(part, rows, n, tau * 0.35, "scipy", driven=True, paired=False)
        np.testing.assert_allclose(d[1]["unit"], ref["unit"], rtol=1e-10, atol=1e-12)
        mass = np.linspace(0, 0.03, n)
        ports = joint.Ports.from_fields([(a["waves"], a["g"]) for a in d], 0.35, mass)
        y = response_at_ports([0.35], [ref["g"][0]], ref["waves"][None, :, 0, 0], mass)
        np.testing.assert_allclose(ports.free[1, ::2], y[0], rtol=1e-10, atol=1e-12)
