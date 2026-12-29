"""Opposite stops, including both contact windows between consecutive samples."""

import unittest

import numpy as np
import torch

from nhp import HBConfig
from nhp.fem import ContactHarmonics, FEMatrices
from nhp.forces import DoubleGap
from nhp.forces.projection import projection_for


class DoubleStopTests(unittest.TestCase):
    def test_missed_contacts_have_nonzero_fundamental_and_tangent(self):
        a, phase, k = 0.03, np.pi / 32, 2.0
        g = np.cos(a)
        q = torch.tensor([[0, 0, np.cos(phase), np.sin(phase), 0, 0, 0, 0]], dtype=torch.float64)
        force = 2 * k / np.pi * (a - np.sin(a) * np.cos(a))
        slope = 2 * k / np.pi * (a + np.sin(a) * np.cos(a))
        for backend in ("analytic", "ad"):
            project = projection_for(backend)
            sampled = project(4, 32, 1, DoubleGap([0], g, k))
            sampled.process(q)
            self.assertFalse(sampled.get_vector().any())
            self.assertFalse(sampled.get_jacobian().any())
            for n in (8, 32, 128):
                event = project(4, n, 1, DoubleGap([0], g, k, integration="event"))
                event.process(q)
                self.assertAlmostEqual((event.get_vector() @ q.T).item(), force, delta=2e-14)
                tangent = (q @ event.get_jacobian() @ q.T).item()
                self.assertAlmostEqual(tangent, slope, delta=3e-12)
                if n == 32:
                    self.assertFalse(event.f_time.any())

    def test_mixed_channels_switch_mode_and_reuse_only_identical_events(self):
        q = torch.tensor([[0.2, 0.0, 0.0, 0.0, 1.2, 1.0, 0.3, 0.0]], dtype=torch.float64)
        force = DoubleGap(
            [0, 1], torch.tensor([[0.3], [2.0]], dtype=q.dtype), -3, integration="event"
        )
        aft = projection_for("analytic")(2, 16, 2, force)
        for mode in ("aft", "event", "event", "aft", "event"):
            force.integration = mode
            aft.process(q)
            ref = projection_for("ad")(2, 16, 2, force)
            ref.process(q)
            torch.testing.assert_close(aft.get_vector(), ref.get_vector())
            torch.testing.assert_close(aft.get_jacobian(), ref.get_jacobian())
            self.assertFalse(aft.get_vector().reshape(-1, 2)[:, 1].any())
        displacement, history = aft.force_history(q)
        old = aft.get_vector().clone()
        force.g[0, 0] = 1.8
        torch.testing.assert_close(aft.x_time, displacement)
        torch.testing.assert_close(aft.f_time, history)
        aft.process(q)
        self.assertTrue(old.any())
        self.assertFalse(aft.get_vector().any())

    def test_coincident_stops_and_zero_stiffness_have_the_expected_derivatives(self):
        q = torch.tensor([[0.2, 0.0, 1.2, 0.3]], dtype=torch.float64)
        for backend in ("analytic", "ad"):
            force = DoubleGap([0], 0.0, 0.0, integration="event")
            force.setfrom("k", q.new_tensor(0.0))
            proj = projection_for(backend)(2, 16, 1, force)
            proj.process(q)
            self.assertFalse(proj.get_vector().any())
            torch.testing.assert_close(proj.get_vector(force.k), q)
            self.assertFalse(proj.get_jacobian().any())
        with self.assertRaises(ValueError):
            DoubleGap([0], 0.0, 0.0, integration="other")

    def test_zero_gap_at_rest_is_linear_even_at_the_common_switch(self):
        q = torch.zeros((1, 6), dtype=torch.float64)
        expected = torch.diag(q.new_tensor([2, 0, 2, 2, 2, 2]))
        for backend in ("analytic", "ad"):
            force = DoubleGap([0], 0.0, 2.0, integration="event")
            proj = projection_for(backend)(3, 16, 1, force)
            proj.process(q)
            torch.testing.assert_close(proj.get_jacobian()[0], expected)
            self.assertFalse(proj.get_vector().any())
            self.assertFalse(proj.get_jacobian(vec2=torch.ones_like(q)).any())

    def test_direct_event_force_keeps_vector_shape_and_legacy_sampled_law(self):
        x = torch.tensor([1.5, -0.5], dtype=torch.float64)
        force = DoubleGap([0, 1], [1.0, 0.25], [1.0, 2.0], integration="event")
        torch.testing.assert_close(force.get_f(x, None, None), x.new_tensor([0.5, -0.5]))
        old = DoubleGap([0, 1], 0.25, 2.0)
        del old.integration  # a law stored before the integration option
        torch.testing.assert_close(old.get_f(x, None, None), x.new_tensor([2.5, -0.5]))

    def test_continuous_h1_gap_balance_is_independent_of_diagnostic_sampling(self):
        h = 2.0**-49
        solver = ContactHarmonics(FEMatrices(K=[[10 + h]], M=[[0.1]]), [[1]], [[1]])
        law = DoubleGap([0], 1.25, 64 * h, integration="event")
        for backend in ("analytic", "ad"):
            for n in (16, 64):
                out = solver.solve(10, [[0], [h]], law, HBConfig(1, n, backend))
                x = out.x[1, 0].real
                a = np.arccos(1.25 / x)
                force = 128 * x / np.pi * (a - np.sin(a) * np.cos(a))
                self.assertAlmostEqual(11 / 16 * x + force, 1.0, delta=1e-10)
                self.assertAlmostEqual(out.reaction[1, 0].real / h, force, delta=1e-12)
                self.assertLess(abs(out.x[1, 0].imag), 1e-11)
