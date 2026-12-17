"""Numerical checks for the synthetic GT2007-27981 companion experiment."""

import unittest
from importlib import import_module

import numpy as np

case = import_module("examples.2007_stochastic_response.run")


class StochasticResponse(unittest.TestCase):
    def test_mixed_derivative_and_phase(self):
        q, baseline, g, h = case.nominal(11.0)
        dx, dy = case.NOMINAL * 1.0e-3

        def response(i, j):
            return case.evaluate(11.0, q, case.NOMINAL + [dx * i, dy * j])[0]

        xp, xm = response(1, 0), response(-1, 0)
        yp, ym = response(0, 1), response(0, -1)
        gradient = [(xp - xm) / (2 * dx), (yp - ym) / (2 * dy)]
        np.testing.assert_allclose(g, gradient, rtol=1.0e-5)
        cross = (response(1, 1) - response(-1, 1) - response(1, -1) + response(-1, -1)) / (
            4 * dx * dy
        )
        np.testing.assert_allclose(
            h,
            [[(xp + xm - 2 * baseline) / dx**2, cross], [cross, (yp + ym - 2 * baseline) / dy**2]],
            rtol=5.0e-5,
        )

    def test_quadratic_gaussian_moments(self):
        q, a, g, h = case.nominal(11.0)
        _, _, mean, sd = case.gaussian_moments(a, g, h)
        exact, reference, slip = case.reference(11.0, q, 3)
        self.assertAlmostEqual(slip, 1.0)
        self.assertLess(abs(mean - exact), 1.0e-5)
        self.assertLess(abs(sd - reference), 1.0e-4)

    def test_stick_transition(self):
        q, _a, _g, _h = case.nominal(7.5)
        _, _, slip = case.reference(7.5, q, 3)
        self.assertGreater(slip, 0.0)
        self.assertLess(slip, 1.0)
