"""Shared-node joint reactions, condensed derivatives and local peak correction."""

import unittest

import numpy as np

from research.interface_reduction.interface import (
    condensed,
    direct,
    flexibility,
    peak,
    responses,
    specimen,
)


class InterfaceReductionTests(unittest.TestCase):
    def test_condensation_matches_full_saddle_system(self):
        model, ports = specimen()
        self.assertEqual(tuple(ports[11, 1:]), (-1, 1))
        for hz in (6, 6.15, 6.344, 6.7):
            expected = direct(model, ports, hz)
            actual = condensed(*flexibility(model, ports, hz))
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-13)

    def test_tip_and_reaction_derivatives_per_hz(self):
        step = 1e-6
        for name, solve in responses().items():
            for hz in (6.15, 6.346, 6.51):
                with self.subTest(method=name, hz=hz):
                    fd = (solve(hz + step)[0] - solve(hz - step)[0]) / (2 * step)
                    np.testing.assert_allclose(solve(hz)[1], fd, rtol=2e-7, atol=1e-12)

    def test_matches_reference_value_but_not_necessarily_slope(self):
        reference = 6.1
        methods = responses(reference=reference)
        x, dx = methods["full"](reference)
        y, dy = methods["constant"](reference)
        np.testing.assert_allclose(y, x, rtol=1e-10, atol=1e-13)
        self.assertGreater(abs(dy[0] / dx[0] - 1), 1e-3)
        np.testing.assert_allclose(methods["linear"](reference), (x, dx), rtol=1e-10, atol=1e-13)

    def test_peak_errors_in_the_stated_window(self):
        methods = responses()
        hz = {name: peak(solve)[0] for name, solve in methods.items()}
        self.assertAlmostEqual(hz["full"], 6.344055394, places=8)
        self.assertLess(abs(hz["linear"] - hz["full"]), 1e-4)
        self.assertGreater(abs(hz["constant"] - hz["full"]), 2e-3)
        with self.assertRaises(ValueError):
            peak(methods["full"], 6.01, 6.05)
