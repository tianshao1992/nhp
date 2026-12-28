"""Transient response, independent time integration and encoder counterexamples."""

import unittest

import numpy as np
from scipy.integrate import quad_vec

from research.mistuning import diamond as d


class DiamondTests(unittest.TestCase):
    def test_causal_quadrature_up_down_and_frozen(self):
        f = np.array([121.0, 125.5, 128.0])
        rate = np.array([6.0, 0.0, -4.0])

        def past(t):
            return np.exp((-5 - 2j * np.pi * (f - 125)) * t + 1j * np.pi * rate * t**2)

        reference, _ = quad_vec(past, 0, 9, epsabs=1e-12, epsrel=1e-12)
        np.testing.assert_allclose(d.chirp(f, rate, 125, 5), reference, atol=1e-11)
        self.assertAlmostEqual(d.chirp(125, 0, 125, 5).item(), 0.2)
        with self.assertRaises(ValueError):
            d.chirp(125, -4, 125, 0)

    def test_order_sign_and_fit(self):
        pair = (124.6, 5.2)
        series = []
        for rate in (-6.0, -2.0, 2.0, 6.0):
            amplitude = abs(d.curve(d.GRID, rate, *pair, transient=True, sigma=0.035))
            series.append(d.Passage(60, 7, 2, rate, 0, 0, 1, amplitude * (10 + rate)))
        estimated = d.fit(series, transient=True, sigma=0.035)
        np.testing.assert_allclose(estimated, pair, rtol=1e-8)
        drive, sg = d.predict(series, estimated, transient=True, sigma=0.035)
        self.assertTrue(np.all(np.diff(drive) > 0))
        self.assertTrue(np.all((drive - sg) * np.array([r.rate for r in series]) > 0))
        with self.assertRaises(ValueError):
            list(d.compare(series, 0.035))

    def test_gaussian_sensor_convolution(self):
        freq, rate = 126.0, 5.0
        dt = np.arange(-400, 401) / d.FS
        w = np.exp(-0.5 * (dt / 0.035) ** 2)
        z = d.chirp(freq + rate * dt, rate, 124.6, 5.2) * np.exp(
            2j * np.pi * ((freq - 125) * dt + rate * dt**2 / 2)
        )
        expected = z @ w / w.sum()
        np.testing.assert_allclose(
            d.curve(freq, rate, 124.6, 5.2, transient=True, sigma=0.035),
            expected,
            atol=1e-11,
            rtol=1e-10,
        )

    def test_independent_encoder_missing_pulse(self):
        t = np.arange(81) / 18
        m = (np.arange(81 * 80) + 0.3) / (18 * 80)
        _, freq, delta = d.shaft(t, m)
        self.assertLess(delta, 1e-10)
        np.testing.assert_allclose(freq, 18)
        with self.assertRaisesRegex(ArithmeticError, "pulses"):
            d.shaft(t, np.delete(m, 801))
        with self.assertRaises(ValueError):
            d.shaft(t[::-1], m)

    def test_strain_peak_is_independent_of_encoder_order(self):
        t = np.arange(8 * d.FS) / d.FS
        y = np.exp(-(((t - 4) / 0.3) ** 2)) * np.cos(2 * np.pi * 124 * t)
        speed = (125 + 3 * (t - 4)) / 7
        events = list(d.crossings(30, y, t, speed))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].eo, 7)
        self.assertAlmostEqual(events[0].drive, 125, places=4)
        self.assertAlmostEqual(events[0].measured, 124, delta=0.04)
        with self.assertRaises(ValueError):
            list(d.crossings(30, y, t, speed, sigma=0))
        with self.assertRaises(ArithmeticError):
            list(d.crossings(30, 0 * y, t, speed))

    def test_probe_clock_and_wrap_do_not_shift_later_blades(self):
        from research.mistuning import diamond_timing as btt

        t = np.arange(21) / 18
        k = t + 0.0002
        active, shift, error = btt.register(t, k)
        self.assertAlmostEqual(shift, 0.0002)
        self.assertLess(error, 1e-12)
        with self.assertRaises(ArithmeticError):
            btt.register(np.delete(t, 5), k)
        angle = 56 + 72 * np.arange(5) + 20.1
        times = (np.arange(19)[:, None] + angle / 360) / 18 + 0.0002
        arrivals = np.sort(np.r_[np.delete(times.ravel(), 7), times[6, 4]])
        groups = list(btt.slots(k, arrivals, active, offset=20.1))
        self.assertEqual([len(row[0]) for row in groups], [19, 19, 18, 19, 18])
        np.testing.assert_allclose(groups[4][0], np.delete(times[:, 4], 6))
        np.testing.assert_allclose(groups[4][1], 0, atol=1e-11)
        with self.assertRaisesRegex(ArithmeticError, "Missing"):
            list(btt.slots(k, np.array([]), active))
