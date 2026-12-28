"""Narrow-band approximation, near-pole failure, and independent displacement reconstruction."""

import unittest

import numpy as np

from nhp.fem.band import CondensedBand
from research.mistuning.arrangement import layouts


class BandTest(unittest.TestCase):
    def test_nonnormal_operator_and_direct_residual(self):
        rng = np.random.default_rng(31)
        d = np.diag([30.0, 80, 40, 60, 130, 180]) + 0.06j * rng.normal(size=(6, 6))
        d += rng.normal(size=d.shape) * 0.4 + 0.2j * np.eye(len(d))
        f = rng.normal(size=len(d)) + 1j * rng.normal(size=len(d))
        c = rng.normal(size=(3, len(d))) + 1j * rng.normal(size=(3, len(d)))
        band = (0.8, 1.04)
        hz = np.linspace(*band, 35)
        exact = np.stack(
            [np.linalg.solve(d - (2 * np.pi * h) ** 2 * np.eye(len(d)), f) for h in hz]
        )
        errors = []
        for j in (0, 2, 8, 16):
            op = CondensedBand(d, f, c, [2, 0, 3], band, degree=j)
            sol = op.solve(hz, tol=0.9, recover=True)
            x = sol.state
            residual = f - x @ d.T + x * (2 * np.pi * hz[:, None]) ** 2
            np.testing.assert_allclose(
                sol.residual, np.linalg.norm(residual, axis=1) / np.linalg.norm(f), atol=1e-12
            )
            np.testing.assert_allclose(sol.response, x @ c.T, rtol=1e-12, atol=1e-13)
            errors.append(np.linalg.norm(x - exact) / np.linalg.norm(exact))
        self.assertTrue(np.all(np.diff(errors) < 0))
        self.assertLess(errors[-1], 1e-9)
        self.assertIsNone(op.solve(hz).state)
        np.testing.assert_allclose(op.solve(hz).response, exact @ c.T, atol=1e-10)

    def test_missed_resonance_and_invalid_input(self):
        d = np.diag([1.0, 2.0, 8.0]).astype(complex)
        f = np.ones(3)
        c = np.eye(3)
        band = (0.0, 1 / np.pi)
        with self.assertRaisesRegex(np.linalg.LinAlgError, "Singular"):
            CondensedBand(d, f, c, [0], band)
        d[1, 1] += 0.01j
        op = CondensedBand(d, f, c, [0], band)
        with self.assertRaisesRegex(ArithmeticError, "Band residual"):
            op.solve(band)
        for bad in ([0.4], [np.nan], [], [-1]):
            with self.assertRaises(ValueError):
                op.solve(bad)
        for keep in ([], [0, 0], [0, 1, 2], [3], [-1], [1.0]):
            with self.assertRaises(ValueError):
                CondensedBand(d, f, c, keep, band)
        for bad in ((1, 1), (-1, 1), (0, np.inf)):
            with self.assertRaises(ValueError):
                CondensedBand(d, f, c, [0], bad)

    def test_layouts_preserve_multiset(self):
        for n in (5, 6):
            d = np.arange(n)
            patterns = layouts(d, 20, 77)
            np.testing.assert_array_equal(patterns, layouts(d, 20, 77))
            np.testing.assert_array_equal(np.sort(patterns), np.tile(d, (24, 1)))
            np.testing.assert_array_equal(patterns[1], d[::-1])
            np.testing.assert_array_equal(patterns[3, ::2], d[: (n + 1) // 2])
