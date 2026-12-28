"""Affine intervals, reclosure, coincident changes and independent full derivatives."""

import unittest

import numpy as np

from research.mistuning import botto, botto_fe
from research.mistuning import botto_friction as bf
from research.mistuning import botto_path as path
from research.mistuning import botto_static as bs


class DovetailPathTest(unittest.TestCase):
    def test_reclosure_and_scalar_query(self):
        w = np.array([[1.0, 0.8], [0.8, 1.0]])
        a = np.array([1.0, 10.0])
        b = np.array([-1.0, -4.0])
        c = path.trace(w, a, b, end=4)
        np.testing.assert_allclose(c.knots, [0.0, 1.0, 2.875, 7 / 2.2, 4])
        np.testing.assert_array_equal(c.opened, [[0, 0], [1, 0], [1, 1], [0, 1]])
        for h in (0.0, 0.7, 2.0, 3.0, 3.5, 4.0):
            s, u = bs.complement(a + h * b, w)
            np.testing.assert_allclose(c.signed(h), u - s, atol=1e-12)
            step = 1e-5
            if 0 < h < 4:
                diff = (c.signed(h + step).clip(min=0) - c.signed(h - step).clip(min=0)) / (
                    2 * step
                )
                np.testing.assert_allclose(diff, c.tangent(h), atol=1e-9)

    def test_coincident_events_and_one_sided_derivatives(self):
        w = np.eye(3)
        a = np.array([1.0, 2.0, -1.0])
        c = path.trace(w, a, -a, end=2.0)
        np.testing.assert_array_equal(c.knots, [0.0, 1.0, 2.0])
        np.testing.assert_array_equal(c.tangent(1, "left"), [-1, -2, 0])
        np.testing.assert_array_equal(c.tangent(1, "right"), [0, 0, 1])
        np.testing.assert_allclose(c.signed([0, 1, 2]), np.array([a, 0 * a, -a]))
        with self.assertRaises(ValueError):
            c.signed(2.1)
        with self.assertRaises(RuntimeError):
            path.trace(w, a, -a, end=2.0, budget=1)

    def test_no_switch_and_narrow_interval(self):
        c = path.trace(np.eye(1), np.array([1.0]), np.array([0.0]))
        np.testing.assert_allclose(c.signed(10), [1.0])
        h = np.array([1.0, 1.0 + 1e-8])
        c = path.trace(np.eye(2), h, -np.ones(2), end=2)
        np.testing.assert_allclose(c.knots[1:3], h, atol=1e-13, rtol=0)
        np.testing.assert_array_equal(c.opened[1], [True, False])

    @unittest.skipUnless(botto.ARCHIVE.is_file(), "Optional 2.43 GB archive required")
    def test_actual_first_opening_and_midpoint_changes(self):
        data = botto_fe.read(botto.ARCHIVE)
        joint = bf.Contact(data)
        k, ids, _ = bs.rig(joint)
        profile = bs.crown(joint, data)
        kn, pull = bf.KN[0], bf.LOADS[0]
        face = bs.Condensed(k, ids, kn).at(kn)
        c = path.relief(face, pull, profile)
        h = c.knots[1]
        self.assertAlmostEqual(h, face.threshold(pull, profile), places=8)
        self.assertEqual(sum(c.opened[0]), 0)
        self.assertEqual(sum(c.opened[-1]), 48)
        self.assertGreater(len(c.opened), len(set(c.index(np.arange(51)))))
        j = np.flatnonzero(c.opened[1])[0]
        self.assertAlmostEqual(kn * c.tangent(h, "left")[j], -10.463, places=2)
        self.assertEqual(c.tangent(h, "right")[j], 0.0)
        for x in (0.0, h - 0.001, h + 0.001, 50.0):
            q = bs.direct(k, ids, kn, pull, profile * x)
            np.testing.assert_allclose(c.signed(x), q[ids] - profile * x, atol=1e-12, rtol=0)
