"""Tiny active or inactive windows in a retained multiharmonic basis."""

import math
import unittest

import numpy as np
import torch

from nhp.forces import DoubleGap, Gap
from nhp.forces.analytic.gap_action import GapAction
from nhp.forces.auto.gap import contact_intervals
from nhp.forces.projection import projection_for


def _project(law, x, backend):
    p = projection_for(backend)(len(x) // 2, 2 * len(x), 1, law)
    p.process(torch.tensor([x], dtype=torch.float64))
    return p


class ShortArcTests(unittest.TestCase):
    def test_rounding_in_a_second_harmonic_and_a_dc_offset(self):
        # x = c + cos(t) + e*cos(2t); h = c + 1 - g + e.  At these
        # amplitudes alpha = sqrt(2h), F_j = 2 alpha^3/(3 pi) + O(alpha^5)
        # for fixed j >= 1. The neglected relative terms are O(1e-15).
        for c, g, e in (
            (0.0, 1 - 2.0**-53, 0.0),
            (0.0, 1 - 2.0**-53, 2.0**-54),
            (0.0, 1 - 2.0**-53, -(2.0**-54)),
            (2.0**-56, 1.0, 0.0),
        ):
            angle = math.sqrt(2 * math.fsum((1.0, -g, c, e)))
            for h in (2, 4):
                x = [c, 0.0, 1.0, 0.0, e, 0.0] + [0.0] * (2 * h - 4)
                for backend in ("analytic", "ad"):
                    with self.subTest(c=c, e=e, h=h, backend=backend):
                        p = _project(Gap([0], g, 1.0, integration="event"), x, backend)
                        v = p.get_vector()[0]
                        j = p.get_jacobian()[0]
                        d = torch.zeros_like(p.get_vector())
                        d[0, 2] = 1
                        dj = p.get_jacobian(vec2=d)[0]
                        actual = [v[0], v[2], v[4], j[0, 0], j[2, 2], j[3, 3], dj[2, 2]]
                        ref = [
                            angle**3 / 3,
                            2 * angle**3 / 3,
                            2 * angle**3 / 3,
                            angle,
                            2 * angle,
                            2 * angle**3 / 3,
                            2 / angle,
                        ]
                        np.testing.assert_allclose(
                            [z.item() for z in actual], np.array(ref) / math.pi, rtol=3e-13, atol=0
                        )

    def test_signed_stop_complement_and_action_without_dense_moments(self):
        angle = 2.0**-26
        x = [0.0, 0.0, 0.0, 1.0] + [0.0] * 12
        q = np.asarray(x).reshape(-1, 2, 1)
        for k in (-3.0, 3.0):
            for cls in (Gap, DoubleGap):
                g = 1 - 2.0**-53
                if cls is Gap:
                    g = math.copysign(g, k)
                law = cls([0], g, k, integration="event")
                scale = k if cls is Gap else 2 * k
                expected = scale * 2 * angle**3 / (3 * math.pi)
                action = GapAction(law, q)
                self.assertAlmostEqual(action.force.ravel()[3] / expected, 1, delta=2e-13)
                tangent = scale * 2 * angle / math.pi
                self.assertAlmostEqual(action.product(q).ravel()[3] / tangent, 1, delta=2e-13)
                for backend in ("analytic", "ad"):
                    with self.subTest(backend=backend, k=k, cls=cls):
                        p = _project(law, x, backend)
                        self.assertAlmostEqual(
                            p.get_vector()[0, 3].item() / expected, 1, delta=2e-13
                        )
                        self.assertAlmostEqual(
                            p.get_jacobian()[0, 3, 3].item() / tangent, 1, delta=2e-13
                        )
            for backend in ("analytic", "ad"):
                law = Gap([0], -math.copysign(1 - 2.0**-53, k), k, integration="event")
                p = _project(law, x, backend)
                j = p.get_jacobian()[0]
                self.assertAlmostEqual(j[0, 0].item() / k, 1 - angle / math.pi, delta=5e-16)
                self.assertAlmostEqual(j[3, 0].item() / abs(k), 2 * angle / math.pi, delta=2e-22)

    def test_intervals_over_period_boundary_and_no_tiny_false_contact(self):
        q = torch.tensor([[0.0, 0.0], [1.0, 0.0], [-(2.0**-54), 0.0]], dtype=torch.float64)
        windows = contact_intervals(q, gap=1 - 2.0**-53)
        angle = math.sqrt(2.0**-53)
        self.assertEqual(windows.shape, (2, 2))
        self.assertAlmostEqual(windows[0, 1].item() / angle, 1.0, delta=1e-13)
        self.assertEqual(windows[0, 0].item(), 0.0)
        self.assertAlmostEqual(windows[1, 0].item(), math.tau - angle, delta=1e-15)
        self.assertEqual(windows[1, 1].item(), math.tau)
        for e in (-(2.0**-53), -(2.0**-52)):
            q[2, 0] = e
            self.assertFalse(contact_intervals(q, gap=1 - 2.0**-53).numel())
            for backend in ("analytic", "ad"):
                p = _project(
                    Gap([0], 1 - 2.0**-53, 1.0, integration="event"), q.flatten().tolist(), backend
                )
                self.assertFalse(p.get_vector().any())
                self.assertFalse(p.get_jacobian().any())

    def test_a_rotated_closed_cap_preserves_phase_and_parameter_curvature(self):
        # With tan(phi)=4/3, this is 5*cos(t-phi) + 25e*cos(2t-2phi).
        # The opposite peak does not actually touch the lower stop.
        e = 2.0**-56
        x = [0.0, 0.0, 3.0, 4.0, -7 * e, 24 * e, 0.0, 0.0]
        half = math.sqrt(10 * e)
        duty = half / math.pi
        first = 10 * half**3 / (3 * math.pi)
        ref = np.array([0.5, 0.0, 0.6, 0.8, -0.28, 0.96]) * first
        for backend in ("analytic", "ad"):
            for bound in (-1, 1):
                law = DoubleGap([0], 5.0, 1.0, integration="event")
                law.setfrom("g", 5.0)
                p = _project(law, [bound * z for z in x], backend)
                with self.subTest(backend=backend, sign=bound):
                    np.testing.assert_allclose(
                        p.get_vector()[0, :6].detach().numpy(), bound * ref, rtol=5e-13, atol=0
                    )
                    self.assertAlmostEqual(
                        p.get_jacobian()[0, 0, 0].item() / duty, 1.0, delta=5e-13
                    )
                    dg = p.get_vector(law.g)[0, 0].item()
                    dgg = p.get_vector([law.g, law.g])[0, 0].item()
                    self.assertAlmostEqual(dg / duty, -bound, delta=5e-13)
                    self.assertAlmostEqual(dgg * 5 * half * math.pi, bound, delta=5e-13)

    def test_true_crossing_at_cut_and_stationary_tangency(self):
        # x(0)=g and x'(0)=2b.  The contact length is 4|b| + O(b^3).
        for b in (-(2.0**-28), 2.0**-28):
            x = [0.0, 0.0, 1.0, 0.0, 0.0, b]
            q = torch.tensor(x, dtype=torch.float64).view(-1, 2)
            cuts = contact_intervals(q, gap=1.0)
            self.assertEqual(cuts.shape, (1, 2))
            self.assertEqual(cuts[0, 0] if b > 0 else cuts[0, 1], 0.0 if b > 0 else math.tau)
            self.assertAlmostEqual(float(torch.diff(cuts).sum()), 4 * abs(b), delta=1e-15)
            expected = 2 * (2 * abs(b)) ** 3 / (3 * math.pi)
            for backend in ("analytic", "ad"):
                p = _project(Gap([0], 1.0, 1.0, integration="event"), x, backend)
                self.assertAlmostEqual(p.get_vector()[0, 2].item() / expected, 1.0, delta=5e-13)
                self.assertAlmostEqual(
                    p.get_vector()[0, 3].item() / (2 * b * expected), 1.0, delta=5e-13
                )
        # Nonzero tail and exactly zero height at the periodic cut.
        x = [0.0, 0.0, 1.0, 0.0, 0.015625, 0.0]
        for backend in ("analytic", "ad"):
            p = _project(Gap([0], 1.015625, 1.0, integration="event"), x, backend)
            self.assertFalse(p.get_vector().any())
            self.assertFalse(p.get_jacobian().any())

    def test_rigid_offset_does_not_erase_a_short_opening(self):
        # f(t)=max(1+A*cos(t),0). The DC force exceeds 1 by a resolvable amount.
        values = []
        for backend in ("analytic", "ad"):
            for offset in (0.0, 2.0**50):
                x = [offset, 0.0, 1.000025, 0.0, 0.0, 0.0]
                p = _project(Gap([0], offset - 1, 1.0, integration="event"), x, backend)
                values.append(p.get_vector()[0, 0].item())
        self.assertGreater(min(values), 1.00000003)
        self.assertLess(max(values) - min(values), 1e-15)

    def test_h257_with_a_real_last_coefficient_uses_no_dense_tangent(self):
        from unittest.mock import patch

        from nhp.forces.gap_arc import _ShortArc

        # 1 - g + e is the height. The e term also affects the curvature
        # by H**2 e, already larger than the tolerance below.
        h = 257
        q = np.zeros((h + 1, 2, 1))
        q[1, 0] = 1
        v = np.zeros_like(q)
        v[0, 0] = 1
        law = Gap([0], 1 - 2.0**-53, 1.0, integration="event")
        for e in (0.0, 2.0**-54, -(2.0**-54)):
            height = 2.0**-53 + e
            alpha = math.sqrt(2 * height / (1 + h**2 * e))
            q[h, 0] = e
            with patch.object(_ShortArc, "matrix", side_effect=AssertionError("dense tangent")):
                op = GapAction(law, q)
                duty = op.product(v)[0, 0, 0]
            self.assertAlmostEqual(
                op.force[1, 0, 0] * 3 * math.pi / (4 * height * alpha), 1, delta=3e-13
            )
            self.assertAlmostEqual(duty * math.pi / alpha, 1, delta=3e-13)

    def test_a_broad_or_multi_window_motion_uses_the_original_bracketing(self):
        from nhp.forces.gap_arc import short_arc

        for a, b, g in ((1.0, 0.0, 0.4), (1.0, 0.01, 0.994), (1.0, 0.2, 1.0), (0.0, 1.0, 1.0)):
            x = np.array([[0.0, 0.0], [a, 0.0], [b, 0.0]])
            self.assertIsNone(short_arc(x, g, 1))
