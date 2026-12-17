import unittest
from collections import Counter
from unittest.mock import patch

import torch

from nhp.forces import Gap
from nhp.forces.analytic.projection import DeriveAFT
from nhp.forces.auto.projection import AutoAFT


class AFTTimingTests(unittest.TestCase):
    def setUp(self):
        self.coefficients = torch.tensor(
            [[0.2, 0.7, 0.4, 0.3, 0.25, 0.9, 0.4, -0.2, 0.1, 0.3, -0.4, 0.2]],
            dtype=torch.float64,
            requires_grad=True,
        )
        self.plot_coefficients = self.coefficients.detach() * 0.5
        self.direction = torch.ones_like(self.coefficients)
        self.force = Gap((1,), g=0.1, k=100.0, integration="event")
        self.force.setfrom("g", 0.1)
        self.gap = self.force.getfrom("g")

    def test_timing_counts_work_once_and_preserves_projection_cache(self):
        for projection in (AutoAFT, DeriveAFT):
            with self.subTest(backend=projection.__name__):
                records = []
                aft = projection(
                    3,
                    128,
                    2,
                    self.force,
                    timing_hook=lambda stage, seconds: records.append((stage, seconds)),
                )
                aft.process(self.coefficients)
                force = aft.get_vector()
                jacobian = aft.get_jacobian()
                aft.get_vector(self.gap)
                aft.get_vector((self.gap, self.gap))
                aft.get_parameter_jacobian(self.gap)
                aft.get_jacobian(vec2=self.direction)
                aft.get_hessian_row(self.direction, self.direction, self.gap)

                cached_displacement, cached_force = aft.x_time, aft.f_time
                displacement, sampled_force = aft.force_history(self.plot_coefficients)
                self.assertIs(aft.get_vector(), force)
                self.assertIs(aft.get_jacobian(), jacobian)
                self.assertIs(aft.x_time, cached_displacement)
                self.assertIs(aft.f_time, cached_force)
                self.assertFalse(displacement.requires_grad)
                self.assertFalse(sampled_force.requires_grad)
                self.assertEqual(
                    Counter(stage for stage, _ in records),
                    {
                        "aft.reconstruct": 2,
                        "aft.sampled_force": 2,
                        "aft.project_force": 1,
                        "aft.jacobian": 1,
                        "aft.parameter_first": 1,
                        "aft.parameter_higher": 1,
                        "aft.mixed_derivative": 1,
                        "aft.directional_derivative": 1,
                        "aft.hessian_row": 1,
                    },
                )
                self.assertTrue(all(seconds >= 0.0 for _, seconds in records))

                reference = projection(3, 128, 2, self.force)
                reference.process(self.plot_coefficients)
                torch.testing.assert_close(displacement, reference.x_time)
                torch.testing.assert_close(sampled_force, reference.f_time)

    def test_disabled_timing_does_not_sample_the_clock(self):
        for projection in (AutoAFT, DeriveAFT):
            with self.subTest(backend=projection.__name__):
                aft = projection(3, 128, 2, self.force)
                with patch(
                    "nhp.timing.perf_counter",
                    side_effect=AssertionError("unexpected clock sampling"),
                ):
                    aft.process(self.coefficients)
                    aft.force_history(self.plot_coefficients)
                    aft.get_jacobian()
                    aft.get_parameter_jacobian(self.gap)
                    aft.get_hessian_row(self.direction, self.direction, self.gap)


if __name__ == "__main__":
    unittest.main()
