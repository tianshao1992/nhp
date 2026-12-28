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

    def test_resonant_shift_uses_double_precision_for_stored_frequencies(self):
        # 1675 Hz is exact even in float16. A zero high-block remainder
        # cannot diagnose a frequency error in the retained block.
        s = (2 * np.pi * 1675.0) ** 2
        f = np.array([1.0, 0.0])
        for loss in (1e-3, 1e-5):
            d = (1 + 1j * loss) * np.diag([s, 4 * s])
            for dtype in (np.float32, np.float16, np.int32, np.float64):
                with self.subTest(dtype=dtype, loss=loss), np.errstate(over="raise"):
                    hz = np.asarray([1665, 1675, 1685], dtype=dtype)
                    op = CondensedBand(d, f, [[1, 0]], [0], hz[[0, 2]])
                    sol = op.solve(hz, recover=True)
                    shifts = (2 * np.pi * hz.astype(float)) ** 2
                    expected = 1 / ((s - shifts) + 1j * loss * s)
                    np.testing.assert_allclose(sol.response[:, 0], expected, rtol=2e-14, atol=0)
                    np.testing.assert_array_equal(sol.residual, 0)
                    for shift, x in zip(shifts, sol.state, strict=True):
                        r = (d - shift * np.eye(2)) @ x - f
                        self.assertLess(np.linalg.norm(r), 1e-13)

    def test_band_edges_are_promoted_before_shift_and_range_checks(self):
        s = (2 * np.pi * 1675.0) ** 2
        d = (1 + 1e-3j) * np.diag([s, 4 * s])
        d[0, 1] = d[1, 0] = 0.02 * s
        args = d, [1, 2], np.eye(2), [0]
        band = np.array([1665, 1685], dtype=np.float32)
        points = np.linspace(*band, 41, dtype=np.float32)
        op = CondensedBand(*args, band, degree=4)
        reference = CondensedBand(*args, band.astype(float), degree=4)
        self.assertEqual((op.center, op.radius), (reference.center, reference.radius))
        sol = op.solve(points, recover=True)
        for freq, x in zip(points, sol.state, strict=True):
            z = d - (2 * np.pi * float(freq)) ** 2 * np.eye(2)
            np.testing.assert_allclose(x, np.linalg.solve(z, [1, 2]), rtol=2e-10, atol=0)
        with self.assertRaises(ValueError):
            op.solve([np.nextafter(float(band[1]), np.inf)])
        for invalid in ([1j, 2j], ["1665", "1685"], [False, True]):
            with self.assertRaises(ValueError):
                CondensedBand(*args, invalid)
            with self.assertRaises(ValueError):
                op.solve(invalid)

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
        for bad in ((1, 1), (-1, 1), (0, np.inf), (1e-210, 2e-210), (1e200, 2e200)):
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
