"""Analytic Gap reuse must preserve event cuts, parameter columns and diagnostics."""

import unittest
from functools import partial

import numpy as np
import torch

from nhp.forces import Gap
from nhp.forces.analytic import gap
from nhp.forces.analytic.projection import DeriveAFT
from nhp.timing import Timings


class GapReuseTests(unittest.TestCase):
    def setUp(self):
        self.timer = Timings()
        self.q = torch.tensor([[0, 0, 0, 0, 1, 0.8, 0.2, -0.1]], dtype=torch.float64)

    def check_fresh(self, aft):
        fresh = DeriveAFT(2, 64, 2, aft.force)
        fresh.process(self.q)
        d = torch.ones_like(self.q)
        torch.testing.assert_close(aft.get_vector(), fresh.get_vector())
        torch.testing.assert_close(aft.get_jacobian(), fresh.get_jacobian())
        torch.testing.assert_close(
            aft.get_directional_jacobian(d), fresh.get_directional_jacobian(d)
        )
        torch.testing.assert_close(aft.x_time, fresh.x_time)
        torch.testing.assert_close(aft.f_time, fresh.f_time)

    def test_same_event_reassembles_into_fresh_global_buffers(self):
        force = Gap((0,), g=0.25, k=3.0, integration="event")
        aft = DeriveAFT(2, 64, 2, force, timing_hook=self.timer)
        self.q[:, 1::2] = self.q[:, ::2]
        aft.process(self.q)
        aft.get_vector().zero_()
        aft.get_jacobian().zero_()
        force.DOF = (1,)
        force.setfrom("k", 3.0)
        aft.process(self.q.clone())
        self.assertEqual(self.timer.summary()["aft.reuse_force"][0], 1)
        self.assertNotIn("aft.reconstruct", self.timer.summary())
        self.check_fresh(aft)
        torch.testing.assert_close(aft.get_vector(force.k), aft.get_vector("k"))

    def test_in_place_edits_invalidate_but_lazy_samples_keep_the_old_state(self):
        force = Gap(
            (0, 1),
            g=torch.tensor([0.2, 0.3], dtype=torch.float64),
            k=np.array([3.0, -4.0]),
            integration="event",
        )
        aft = DeriveAFT(2, 64, 2, force, timing_hook=self.timer)
        for values, index, change in (
            (force.k, 1, -1),
            (force.g, 0, 0.1),
            (self.q, (0, 4), 1e-14),
        ):
            aft.process(self.q)
            history = aft.force_history(self.q)
            before = self.timer.summary()["aft.project_force"][0]
            values[index] += change
            torch.testing.assert_close(aft.x_time, history[0])
            torch.testing.assert_close(aft.f_time, history[1])
            self.assertIs(aft.f_time, aft.f_time)
            aft.process(self.q)
            self.assertEqual(self.timer.summary()["aft.project_force"][0], before + 1)
            self.check_fresh(aft)

    def test_parameter_shape_and_integration_mode_are_part_of_the_key(self):
        force = Gap((0, 1), g=0.2, k=3.0, integration="event")
        aft = DeriveAFT(2, 64, 2, force, timing_hook=self.timer)
        aft.process(self.q)
        aft.get_vector("k")
        force.k = torch.full((2, 1), 3.0, dtype=torch.float64)
        aft.process(self.q)
        with self.assertRaises(ValueError):
            aft.get_vector("k")
        for mode in ("aft", "aft", "event"):
            force.integration = mode
            aft.process(self.q)
            self.check_fresh(aft)
        self.assertNotIn("aft.reuse_force", self.timer.summary())

    def test_subclasses_and_custom_projectors_remain_eager(self):
        class ObservedGap(Gap):
            def get_f(self, x, dx, d2x):
                return 2 * super().get_f(x, dx, d2x)

        custom = Gap((0,), g=0.2, k=3.0, integration="event")
        custom.prepare_analytic = partial(gap.prepare, custom)
        for force in (ObservedGap((0,), g=0.2, k=3.0, integration="event"), custom):
            aft = DeriveAFT(2, 64, 2, force, timing_hook=self.timer)
            aft.process(self.q)
            aft.process(self.q)
            self.check_fresh(aft)
        calls = self.timer.summary()
        self.assertNotIn("aft.reuse_force", calls)
        self.assertEqual(calls["aft.sampled_force"][0], 4)
        self.assertEqual(calls["aft.project_force"][0], 4)
