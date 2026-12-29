"""Same-frequency checks on the two-turn B05 response, near the lower graze."""

from dataclasses import replace
from unittest import TestCase

from mpmath import mp

from research.stiff_contact import grazing_double as gd


class DoublePassageTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pair = gd.compare("0.5")

    def test_same_drive_different_cycles(self):
        one = self.pair.single
        two = self.pair.double
        self.assertEqual(one.omega, two.omega)
        self.assertLess(abs(abs(one.load) - abs(two.load)), 1e-38)
        self.assertAlmostEqual(float(two.widths[0] / two.widths[1]), 3, places=13)
        self.assertAlmostEqual(
            float((one.omega - self.pair.grazing) * 10**12), 1.01932474773063, places=12
        )
        self.assertGreater(self.pair.reference.radius, 1.44)
        self.assertLess(self.pair.alternate.radius, 0.64)

    def test_closure_cannot_be_confused_with_a_repeated_single(self):
        one = self.pair.reference
        two = self.pair.alternate
        self.assertLess(max(one.first_turn_position, one.first_turn_velocity), 1e-32)
        self.assertGreater(two.first_turn_velocity, 4e-11)
        self.assertLess(max(two.position_defect, two.velocity_defect), 1e-32)

    def test_precision_and_no_global_context_change(self):
        before = mp.dps
        ref = gd.compare("0.5", digits=75)
        self.assertEqual(mp.dps, before)
        self.assertLess(abs(self.pair.single.omega - ref.single.omega), 1e-35)
        self.assertLess(abs(self.pair.double.widths[0] - ref.double.widths[0]), 1e-35)
        self.assertLess(abs(self.pair.alternate.radius - ref.alternate.radius), 1e-28)

    def test_small_asymmetry_and_next_instability(self):
        near = gd.compare("0.001")
        self.assertGreater(near.reference.radius, 1)
        self.assertLess(near.alternate.radius, 1)
        self.assertLess(near.double.omega, self.pair.double.omega)
        self.assertGreater(near.alternate.minus_one, 0)
        later = gd.compare("0.7")
        self.assertGreater(later.alternate.radius, 1.82)
        self.assertLess(later.alternate.minus_one, 0)

    def test_reject_symmetric_and_unresolved_data(self):
        for eps in ("0", "-0.01", "0.0001", "1", "nan"):
            with self.subTest(eps=eps), self.assertRaises(ValueError):
                gd.compare(eps)
        with self.assertRaises(ValueError):
            gd.compare("0.5", digits=20)

    def test_independent_replay_rejects_changed_crossing(self):
        ctx = mp.clone()
        ctx.dps = 45
        path = self.pair.double
        a, b = path.widths
        v1, v2 = path.velocities
        bad = (
            replace(path, widths=(a, a)),
            replace(path, velocities=(v1, v2 * 2)),
            replace(path, velocities=(-v1, v2)),
            replace(path, load=path.load / 2),
            replace(path, centers=(0, path.centers[1] * 2)),
        )
        for i, trial in enumerate(bad):
            with self.subTest(i=i), self.assertRaises(ArithmeticError):
                gd._check(ctx, trial)
