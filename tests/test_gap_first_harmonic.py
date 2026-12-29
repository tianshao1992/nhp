"""Binary64 inputs near first contact and the loss of the last open interval."""

import math
import unittest

import numpy as np
import torch

from nhp.forces import DoubleGap, Gap
from nhp.forces.auto.gap import contact_intervals
from nhp.forces.projection import projection_for


class FirstHarmonicTests(unittest.TestCase):
    @staticmethod
    def _project(law, x, backend):
        project = projection_for(backend)(2, 32, 1, law)
        project.process(torch.tensor([x], dtype=torch.float64))
        return project

    def test_short_pulse_retains_force_duty_and_curvature(self):
        # For g = 1 - 2^-53, alpha=acos(g) is 2^-26 to working precision.
        # The omitted relative O(alpha**2) terms are below the tolerance.
        angle = 2.0**-26
        g = math.nextafter(1.0, 0.0)
        for backend in ("analytic", "ad"):
            for law, scale in ((Gap, 1), (DoubleGap, 2)):
                with self.subTest(backend=backend, law=law):
                    x = [0.0, 0.0, 1.0, 0.0]
                    p = self._project(law([0], g, 1.0, integration="event"), x, backend)
                    j = p.get_jacobian()[0]
                    d = torch.tensor([x], dtype=torch.float64)
                    dj = p.get_jacobian(vec2=d)[0]
                    np.testing.assert_allclose(
                        [
                            p.get_vector()[0, 2].item(),
                            j[0, 0].item(),
                            j[2, 2].item(),
                            j[3, 3].item(),
                            dj[2, 2].item(),
                        ],
                        np.array([2 * angle**3 / 3, angle, 2 * angle, 2 * angle**3 / 3, 2 / angle])
                        * scale
                        / math.pi,
                        rtol=3e-13,
                        atol=0,
                    )

    def test_rounded_unit_radius_and_rounded_dc_difference(self):
        # Reference from the exact dyadic inputs, not a rounded hypot or x0-g.
        # Fcos = a (alpha - sin(alpha)cos(alpha))/pi, duty = alpha/pi.
        examples = [
            ((0.0, 0.0, 0.6, 0.8), 3.768039530599177e-26, 2.121217678240469e-9),
            ((2.0**-56, 0.0, 1.0, 0.0), 3.1030175078763345e-26, 1.6769698190635183e-9),
            ((0.0, 0.0, 1.0, 2.0**-28), 1.0970823609799686e-26, 1.1857967309049915e-9),
        ]
        for x, force, duty in examples:
            for backend in ("analytic", "ad"):
                with self.subTest(x=x, backend=backend):
                    p = self._project(Gap([0], 1.0, 1.0, integration="event"), x, backend)
                    np.testing.assert_allclose(
                        [p.get_vector()[0, 2].item(), p.get_jacobian()[0, 0, 0].item()],
                        [force, duty],
                        rtol=3e-13,
                        atol=0,
                    )
            intervals = contact_intervals(torch.tensor(x, dtype=torch.float64).view(2, 2), gap=1.0)
            self.assertAlmostEqual(float(torch.diff(intervals).sum()) / math.tau, duty, delta=3e-16)

    def test_complement_negative_stiffness_and_exact_tangencies(self):
        g = math.nextafter(1.0, 0.0)
        angle = 2.0**-26
        for backend in ("analytic", "ad"):
            for k in (-3.0, 3.0):
                with self.subTest(backend=backend, k=k):
                    x = [0.0, 0.0, 0.0, 1.0]
                    p = self._project(
                        Gap([0], -math.copysign(g, k), k, integration="event"), x, backend
                    )
                    self.assertAlmostEqual(
                        p.get_jacobian()[0, 0, 0].item() / k, 1 - angle / math.pi, delta=5e-16
                    )
                    self.assertAlmostEqual(
                        p.get_jacobian()[0, 3, 0].item() / abs(k), 2 * angle / math.pi, delta=2e-22
                    )
                    for gap in (1.0, math.nextafter(1.0, 2.0)):
                        p = self._project(
                            Gap([0], math.copysign(gap, k), k, integration="event"), x, backend
                        )
                        self.assertFalse(p.get_vector().any())
                        self.assertFalse(p.get_jacobian().any())

    def test_interval_boundary_is_not_an_extra_zero_width_contact(self):
        for a, b in (
            (1.0, -(2.0**-51)),
            (-1.0, -(2.0**-52)),
            (0.0, 1.0),
            (0.0, -1.0),
            (2.0, 1.0),
            (0.6, 0.8),
            (-0.6, -0.8),
        ):
            with self.subTest(a=a, b=b):
                q = torch.tensor([[0.0, 0.0], [a, b]], dtype=torch.float64)
                cuts = contact_intervals(q, gap=a)
                self.assertEqual(cuts.shape, (1, 2))
                self.assertEqual(cuts[0, 0] if b > 0 else cuts[0, 1], 0.0 if b > 0 else math.tau)
                self.assertGreater(cuts[0, 1], cuts[0, 0])
                if a == -1.0:
                    self.assertEqual(cuts[0, 0], 2 * math.atan(2.0**-52))

    def test_binary32_inputs_near_tangency(self):
        q = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float32)
        for backend in ("analytic", "ad"):
            p = projection_for(backend)(2, 32, 1, Gap([0], 1.0, 1.0, integration="event"))
            p.process(q)
            self.assertFalse(p.get_vector().any())
