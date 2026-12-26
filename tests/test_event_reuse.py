"""Reuse must preserve contact topology, derivatives and sampled diagnostics."""

import unittest
from math import tau
from unittest.mock import patch

import numpy as np
import torch

from nhp.forces import Friction, events
from nhp.forces.analytic.projection import DeriveAFT
from nhp.timing import Timings


class EventReuseTests(unittest.TestCase):
    def setUp(self):
        self.force = Friction((0, 1), 2.0, 1.0, 0.5, 0.3, integration="event")
        self.q = torch.tensor([[0, 0, 0, 0, 1, 0.8, 0.2, -0.1]], dtype=torch.float64)
        self.timer = Timings()
        self.aft = DeriveAFT(2, 64, 2, self.force, timing_hook=self.timer)

    def test_same_local_values_reuse_events_but_not_user_buffers(self):
        aft = self.aft
        aft.process(self.q)
        direction = torch.ones_like(self.q)
        v, j = aft.get_vector().clone(), aft.get_jacobian().clone()
        dj = aft.get_directional_jacobian(direction)
        aft.get_vector().zero_()
        aft.get_jacobian().zero_()
        self.force.setfrom("n0", self.force.n0)
        aft.process(self.q.clone())
        torch.testing.assert_close(aft.get_vector(), v)
        torch.testing.assert_close(aft.get_jacobian(), j)
        torch.testing.assert_close(aft.get_directional_jacobian(direction), dj)
        torch.testing.assert_close(aft.get_vector(self.force.n0), aft.get_vector("n0"))
        calls = self.timer.summary()
        self.assertEqual(calls["aft.project_force"][0], 1)
        self.assertEqual(calls["aft.reuse_force"][0], 1)
        self.assertNotIn("aft.reconstruct", calls)

    def test_lazy_history_uses_original_state_and_in_place_edits_invalidate(self):
        self.force.setfrom("n0", 0.5)
        aft = self.aft
        aft.process(self.q)
        expected = aft.force_history(self.q)
        with torch.no_grad():
            self.q[0, 4] *= 0.7
            self.force.n0.add_(1.0)
        torch.testing.assert_close(aft.f_time, expected[1])
        torch.testing.assert_close(aft.x_time, expected[0])
        self.assertIs(aft.x_time, aft.x_time)
        self.assertFalse(aft.f_time.requires_grad)
        self.assertEqual(self.timer.summary()["aft.sampled_force"][0], 2)
        aft.process(self.q)
        with torch.no_grad():
            self.force.n0.sub_(1.0)
        aft.process(self.q)
        self.q[0, 4] += 1e-14
        aft.process(self.q)
        self.assertEqual(self.timer.summary()["aft.project_force"][0], 4)
        fresh = DeriveAFT(2, 64, 2, self.force)
        fresh.process(self.q)
        torch.testing.assert_close(aft.get_vector(), fresh.get_vector())
        torch.testing.assert_close(aft.get_jacobian(), fresh.get_jacobian())

    def test_prescribed_phase_and_amplitude_are_part_of_the_state(self):
        law = Friction((0,), 2, 1, 0.5, 0.3, a0=0.7, integration="event")
        law.setfrom("phase", 0.0)
        aft = DeriveAFT(2, 64, 2, law, timing_hook=self.timer)
        aft.process(self.q)
        original = aft.force_history(self.q)
        with torch.no_grad():
            law.phase.add_(0.4)
        torch.testing.assert_close(aft.f_time, original[1])
        aft.process(self.q)
        fresh = DeriveAFT(2, 64, 2, law)
        fresh.process(self.q)
        torch.testing.assert_close(aft.get_jacobian(), fresh.get_jacobian())
        expected = aft.force_history(self.q)
        law.a0 = 0.2
        torch.testing.assert_close(aft.f_time, expected[1])
        aft.process(self.q)
        self.assertEqual(self.timer.summary()["aft.project_force"][0], 3)
        self.assertNotIn("aft.reuse_force", self.timer.summary())

    def test_sign_bound_keeps_grazing_and_thin_windows_on_root_path(self):
        with patch.object(events, "find_crossings", wraps=events.find_crossings) as roots:
            q = np.array([[2.0, 0], [0.0, 1.0]])
            self.assertEqual(events.closed_windows(q), ([(0.0, tau)], True))
            self.assertEqual(events.closed_windows(-q), ([], False))
            roots.assert_not_called()
            for dc in (1.0, np.nextafter(1.0, 2.0), -1 + 1e-9):
                q[0, 0] = dc
                windows, whole = events.closed_windows(q)
            self.assertEqual(roots.call_count, 3)
            self.assertFalse(whole)
            self.assertEqual(len(windows), 1)
            self.assertLess(windows[0][1] - windows[0][0], 1e-3)
