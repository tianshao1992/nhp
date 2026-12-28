"""Check static condensation, contact loss and support reactions without proprietary input."""

import unittest

import numpy as np

from research.mistuning import botto, botto_fe
from research.mistuning import botto_friction as bf
from research.mistuning import botto_static as bs


class SeatingTest(unittest.TestCase):
    def setUp(self):
        # Two parallel paths. Each has an elastic link and a unilateral spring in series.
        self.k = np.array([[4.0, 0.0, -4.0], [0.0, 12.0, -12.0], [-4.0, -12.0, 16.0]])
        self.ids = np.arange(2)
        self.base = bs.Condensed(self.k, self.ids, 6.0)

    def test_load_control_and_first_opening(self):
        # k1=3, k2=6, so at F=2 the second path detaches at h=2/3.
        profile = np.array([0.0, 1.0])
        face = self.base.at(12.0)
        self.assertAlmostEqual(face.threshold(2.0, profile), 2 / 3)
        self.assertEqual(face.threshold(2.0, profile, 0.5), 0.0)
        for h in (0.0, 0.1, 0.66, 0.67, 2.0):
            gap = h * profile
            q = face.solve(2.0, gap)
            d = min((2 + 6 * h) / 9, 2 / 3)
            self.assertAlmostEqual(q[-1], d)
            p = 12 * np.maximum(q[:-1] - gap, 0)
            np.testing.assert_allclose(p, [3 * d, max(6 * (d - h), 0)], atol=1e-12)
            self.assertLess(bs.residual(self.k, self.ids, 12, 2, gap, q), 1e-12)

    def test_change_reference_and_stiffness(self):
        for kn in (1.0, 6.0, 60.0):
            face = self.base.at(kn)
            for gap in (np.array([0.1, 0.3]), np.array([2.0, 0.0])):
                q = face.solve(1.0, gap)
                full = bs.direct(self.k, self.ids, kn, 1.0, gap)
                np.testing.assert_allclose(q, full, atol=1e-12)
                self.assertAlmostEqual(sum(kn * np.maximum(q[:-1] - gap, 0)), 1.0)

    def test_contact_can_reclose_after_first_guess(self):
        b = np.array([-1.0, -0.6])
        w = np.array([[1.0, 0.8], [0.8, 1.0]])
        s, u = bs.complement(b, w)
        np.testing.assert_allclose(s, [1.0, 0.0])
        np.testing.assert_allclose(u, [0.0, 0.2], atol=1e-14)
        with self.assertRaises(RuntimeError):
            bs.complement(b, w, limit=1)
        with self.assertRaises(np.linalg.LinAlgError):
            bs.complement(b, -w)

    def test_invalid_inputs(self):
        for kn in (0.0, np.inf, -1.0):
            with self.assertRaises(ValueError):
                self.base.at(kn)
            with self.assertRaises(ValueError):
                bs.Condensed(self.k, self.ids, kn)
        for pull, g in ((-1, [0, 0]), (1, [0, np.nan]), (1, [0])):
            with self.assertRaises(ValueError):
                self.base.at(12.0).solve(pull, g)

    @unittest.skipUnless(botto.ARCHIVE.is_file(), "Optional 2.43 GB archive required")
    def test_real_dovetail(self):
        data = botto_fe.read(botto.ARCHIVE)
        joint = bf.Contact(data)
        k, ids, arm = bs.rig(joint)
        self.assertEqual(k.shape, (1267, 1267))
        self.assertEqual(len(ids), 132)
        profile = bs.crown(joint, data)
        base = bs.Condensed(k, ids, bf.KN[0])
        for i, depth, n_open in ((0, 17.03622, 48), (-1, 25.86072, 32)):
            kn, pull = bf.KN[i], bf.LOADS[i]
            face = base.at(kn)
            h = face.threshold(pull, profile)
            self.assertAlmostEqual(h, depth, places=4)
            for level, expected in ((0.0, 0), (h - 1e-4, 0), (50.0, n_open)):
                g = level * profile
                q = face.solve(pull, g)
                self.assertLess(bs.residual(k, ids, kn, pull, g, q), 1e-10)
                self.assertEqual(sum(q[ids] < g), expected)
                np.testing.assert_allclose(
                    bs.reactions(joint, arm, q), [-pull, pull], atol=1e-5, rtol=0
                )
            self.assertTrue(
                np.any(face.solve(pull, (h + 1e-4) * profile)[ids] < (h + 1e-4) * profile)
            )
            full = bs.direct(k, ids, kn, pull, g)
            np.testing.assert_allclose(q[ids] * kn, full[ids] * kn, atol=1e-7, rtol=0)
