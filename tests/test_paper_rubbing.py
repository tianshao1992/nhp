"""Petrov 2019 cosine forcing. Recreate the full-slip corner without cached curves."""

from importlib import import_module
from unittest import TestCase
from unittest.mock import patch

import numpy as np

paper = import_module("papers.2019_high_energy_rubbing.run")


class RubbingTests(TestCase):
    def test_cosine_sweep_crosses_full_slip(self):
        # The original Windows MINPACK failure occurred at the 121st descending point.
        rows = paper.sweep(**paper.CASES["cos20"])
        self.assertEqual(rows.shape, (361, 26))
        self.assertTrue(np.isfinite(rows).all())
        self.assertLess(rows[:, 3].max(), 1e-6)
        w = 14.0
        (row,) = rows[rows[:, 0] == w]
        response = 100 / complex(40 - w**2, 0.4 * w)
        self.assertGreater(20 / w - abs(2 + response), 0.068)
        self.assertAlmostEqual(row[2], -6.0, places=11)
        self.assertLess(row[3], 1e-10)
        np.testing.assert_allclose(row[6:8], [response.real, -response.imag], rtol=0, atol=1e-11)
        np.testing.assert_allclose(row[8:], 0.0, rtol=0, atol=1e-11)

    def test_full_slip_bound_weights_the_harmonics(self):
        # Total speed bound = hypot(3,4) + 2*0.5 = 6. Equality can graze.
        q = np.array([-6.0, 0.0, 3.0, 4.0, 0.5, 0.0])
        for sign in (1, -1):
            self.assertFalse(paper._one_way(q, sign * 5.99))
            self.assertFalse(paper._one_way(q, sign * 6.0))
            self.assertTrue(paper._one_way(q, sign * 6.01))

    def test_finite_full_slip_root_preempts_bad_trial(self):
        def bad_step(fun, x0, args, **kwargs):
            # v=250, zero excitation. The DC solution is exact at every frequency.
            x = np.zeros_like(x0)
            x[0] = -6
            fun(x, *args)
            fun(x * np.nan, *args)
            self.fail("Nonfinite step should have been preempted")

        with patch.object(paper, "root", bad_step):
            data = paper.sweep(speed=250, excitation=0, H=1, step=18)
        np.testing.assert_allclose(data[:, 2], -6)
        np.testing.assert_allclose(data[:, 3], 0, atol=1e-12)

    def test_no_silent_recovery_outside_full_slip(self):
        def bad_step(fun, x0, args, **kwargs):
            fun(x0, *args)
            fun(np.full_like(x0, np.nan), *args)

        with patch.object(paper, "root", bad_step):
            for speed, excitation in ((0, 0), (250, 100)):
                with self.subTest(speed=speed):
                    with self.assertRaisesRegex(ValueError, "finite inputs"):
                        paper.sweep(speed=speed, excitation=excitation, H=1, step=18)
