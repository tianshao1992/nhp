"""Fixed-frequency references, contact loss, repeated periods and invalid geometry."""

from dataclasses import replace
from unittest import TestCase

from mpmath import mp

from research.stiff_contact import grazing_four as gf


class FourTurnTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hit = gf.compare(half_width="1.3e-7")
        cls.touch = gf.compare(half_width=0)
        cls.free = gf.compare(clearance="4e-14")

    def test_same_frequency_and_minimal_period(self):
        x = self.hit
        self.assertEqual(x.single.omega, x.four.omega)
        self.assertEqual(x.double.omega, x.four.omega)
        self.assertEqual(x.check.contacts, 4)
        self.assertLess(x.check.radius, 0.41)
        self.assertGreater(x.single_check.radius, 1.55)
        self.assertGreater(x.double_check.radius, 1.14)
        self.assertGreater(x.check.half_cycle_velocity, 2e-12)
        self.assertLess(max(x.check.position_defect, x.check.velocity_defect), 1e-31)

    def test_zero_duration_gives_no_transverse_classification(self):
        x = self.touch
        self.assertEqual(x.four.velocities[1], 0)
        self.assertEqual(x.four.widths[1], 0)
        self.assertEqual(x.clearance, 0)
        self.assertEqual(x.check.contacts, 3)
        self.assertIsNone(x.check.radius)
        self.assertIsNone(x.check.minus_one)
        self.assertAlmostEqual(
            float((x.four.omega - x.grazing) * 10**12), 1.1050521636104, places=11
        )

    def test_limit_from_each_side_and_precision(self):
        near = gf.compare(half_width="1e-12")
        missed = gf.compare(clearance="1e-20")
        high = gf.compare(clearance=0, digits=75)
        self.assertLess(near.four.omega, self.touch.four.omega)
        self.assertLess(self.touch.four.omega, missed.four.omega)
        self.assertLess(missed.four.omega - near.four.omega, 2e-21)
        self.assertLess(abs(high.four.omega - self.touch.four.omega), 1e-35)
        self.assertGreater(near.four.velocities[1], 0)
        self.assertEqual(missed.four.velocities[1], 0)
        self.assertEqual(missed.check.contacts, 3)

    def test_missed_contact_can_precede_instability(self):
        later = gf.compare(clearance="6e-14")
        self.assertLess(self.free.check.radius, 0.69)
        self.assertGreater(self.free.check.minus_one, 0)
        self.assertGreater(later.check.radius, 1.11)
        self.assertLess(later.check.minus_one, 0)
        self.assertEqual(later.check.contacts, 3)
        self.assertGreater(later.four.omega, self.free.four.omega)

    def test_wrong_maximum_and_repeated_period_are_rejected(self):
        m = mp.clone()
        m.dps = 45
        x = self.free
        with self.assertRaises(ArithmeticError):
            gf._replay(m, x.four, 2 * x.clearance)
        p = x.double
        repeated = replace(
            p, widths=p.widths * 2, centers=p.centers * 2, velocities=p.velocities * 2
        )
        with self.assertRaises(ArithmeticError):
            gf._replay(m, repeated, m.zero)
        with self.assertRaises(ArithmeticError):
            gf._replay(m, self.hit.four, x.clearance)

    def test_require_one_resolved_coordinate(self):
        for args in (
            {},
            dict(half_width=0, clearance=0),
            dict(half_width="-1e-7"),
            dict(half_width="2.5e-7"),
            dict(clearance="1e-22"),
            dict(clearance="inf"),
            dict(half_width="nan"),
            dict(clearance=0, digits=22),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                gf.compare(**args)
