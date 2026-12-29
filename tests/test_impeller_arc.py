"""Numerical checks of an opt-in stiffness arc. No TD-13 mesh or cache required."""

import unittest
from math import acos, log, pi, sin
from unittest.mock import patch

import numpy as np
from scipy.optimize import brentq

from nhp.harmonic.receptance import _pairs
from research.mistuning import check_impeller_arc as check
from research.mistuning import impeller_joint as joint
from research.mistuning.impeller_arc import SectionJump, StiffnessArc
from research.mistuning.impeller_stiffness import path


def stiffness(a):
    # q_n = -1 + a cos(theta), force k max(q_n, 0), G0 = 0, G1 = -1.
    theta = acos(1 / a)
    return pi * (a - 1.07) / (a * theta - sin(theta))


class ArcTests(unittest.TestCase):
    def setUp(self):
        self.ports = joint.Ports(
            1.0,
            np.zeros(1),
            np.eye(2),
            1e-6 * np.array([[0.0, -1.0], [0.0, 1.07]]),
            1e-6 * np.array([np.zeros((2, 2)), np.diag([0.0, -1.0])]),
        )
        self.arc = StiffnessArc(self.ports, 1, 0.0, scale=0.25)
        self.initial = next(path(self.ports, 1, 0.0, [2.5], mode="fixed", polish=True))
        self.start = self.arc.start(2.5, self.initial.solution)

    def test_baseline_rejects_above_fold_and_arc_finds_two_roots(self):
        fixed = list(path(self.ports, 1, 0.0, [2.5, 2.8], mode="fixed", polish=True))
        self.assertIsNone(fixed[-1].solution)
        self.assertTrue(fixed[-1].failure)
        hits = []
        previous = self.start
        for _ in range(14):
            current = self.arc.advance(previous, 0.02)
            q, r, _ = current.solution
            a = q[1, 1].real
            self.assertAlmostEqual(stiffness(a), current.ky, delta=2e-8)
            self.assertAlmostEqual(r[1, 1], a - 1.07, delta=1e-9)
            self.assertAlmostEqual(q[0, 1], -1.0)
            self.assertTrue(np.all(q[0].imag == 0.0) and np.all(r[0].imag == 0.0))
            self.assertLessEqual(current.motion_error, 1e-9)
            self.assertLessEqual(current.force_error, 1e-8)
            dz = np.r_[_pairs(q - previous.solution[0]), 0.25 * log(current.ky / previous.ky)]
            self.assertAlmostEqual(previous.tangent @ dz, 0.02, delta=1e-11)
            if (current.ky - 2.7) * (previous.ky - 2.7) < 0:
                hits.append(self.arc.intersect(previous, current, 2.7))
            previous = current
        self.assertEqual(len(hits), 2)
        self.assertGreater(hits[0].tangent[-1], 0)
        self.assertLess(hits[1].tangent[-1], 0)
        for hit, (a, b) in zip(hits, [(1.1, 1.25), (1.3, 1.5)], strict=True):
            reference = brentq(lambda x: stiffness(x) - 2.7, a, b)
            self.assertAlmostEqual(hit.solution[0][1, 1], reference, delta=1e-8)
            self.assertEqual(hit.ky, 2.7)

    def test_rejects_turn_and_nonlocal_brackets(self):
        left = self.start
        for _ in range(5):
            left = self.arc.advance(left, 0.02)
        right = self.arc.advance(left, 0.02)
        self.assertLess(left.tangent[-1] * right.tangent[-1], 0)
        with self.assertRaisesRegex(ArithmeticError, "turn"):
            self.arc.intersect(left, right, (left.ky + right.ky) / 2)
        with self.assertRaises(ValueError):
            self.arc.intersect(self.start, right, 2.7)
        with self.assertRaises(ValueError):
            self.arc.intersect(left, right, 2.8)

    def test_reverse_orientation_and_rejected_correction_preserve_seed(self):
        q = self.start.solution[0].copy()
        reverse = self.arc.start(2.5, self.initial.solution, sign=-1)
        self.assertLess(self.arc.advance(reverse, 0.005).ky, 2.5)
        with patch.object(joint, "check_history", side_effect=ArithmeticError("changed slip")):
            with self.assertRaisesRegex(ArithmeticError, "changed slip"):
                self.arc.advance(self.start, 0.02)
        np.testing.assert_array_equal(self.start.solution[0], q)
        self.assertGreater(self.arc.advance(self.start, 0.02).ky, 2.5)

    def test_unbalanced_reaction_even_with_blocked_dc(self):
        q, r, y = self.initial.solution
        bad = r.copy()
        bad[0, 1] += 2e-8
        # Changing the DC reaction does not affect y because G0 is zero.
        with self.assertRaisesRegex(ArithmeticError, "reaction"):
            self.arc.start(2.5, (q, bad, y))
        bad[0, 0] = 0.1j
        with self.assertRaises(ValueError):
            self.arc.start(2.5, (q, bad, y))

    def test_log_columns_with_preload_complex_cross_terms_and_slip(self):
        ports = joint.Ports(
            1.0,
            np.zeros(1),
            np.eye(2),
            1e-6 * np.array([[0.0, -0.2], [1j, 1.35]]),
            1e-6 * np.array([np.eye(2), [[1.0, 0.2j], [0.2j, 1 - 0.1j]]]),
        )
        arc = StiffnessArc(ports, 1, 0.3, scale=0.18)
        eq = arc._equation(2.5)
        x = eq.free.copy()
        h = 2e-6
        plus, minus = [arc._equation(2.5 * np.exp(t / arc.scale)) for t in (h, -h)]
        dx = (plus.residual(x) - minus.residual(x)) / (2 * h)
        dr = (minus.reaction(x) - plus.reaction(x)) / (2 * h)
        self.assertGreater(abs(dr[4]), 0.01)
        np.testing.assert_allclose(dx, arc._motion_jac(eq, x)[:, -1], rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(dr, arc._force_jac(eq, x)[:, -1], rtol=1e-7, atol=1e-8)

    def test_invalid_parameters_and_foreign_points(self):
        for order, preload, scale in [(2, 0, 1), (1, -1, 1), (1, 0, 0), (1, np.nan, 1)]:
            with self.assertRaises(ValueError):
                StiffnessArc(self.ports, order, preload, scale=scale)
        other = StiffnessArc(self.ports, 1, 0.0, scale=0.5)
        with self.assertRaises(ValueError):
            other.advance(self.start, 0.02)
        for value in [0.0, -0.5, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                self.arc.advance(self.start, value)
            with self.assertRaises(ValueError):
                self.arc.start(value, self.initial.solution)

    def test_force_correction_restores_both_reaction_and_section(self):
        q, r, _ = self.start.solution
        normal = self.start.tangent
        seed = np.r_[_pairs(q), 0.0]
        trial = np.r_[_pairs(r), 0.0001]
        trial[5] += 0.0002
        ky, solution, z = self.arc._reaction(2.5, seed, normal, trial)
        self.assertAlmostEqual(ky, 2.5, delta=1e-8)
        self.assertLess(abs(normal @ (z - seed)), 1e-11)
        np.testing.assert_allclose(solution[0], q, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(solution[1], r, rtol=0.0, atol=1e-8)

    def test_rejects_changed_root_even_if_balanced(self):
        left = self.start
        for _ in range(2):
            left = self.arc.advance(left, 0.02)
        right = self.arc.advance(left, 0.02)
        high = brentq(lambda a: stiffness(a) - 2.7, 1.3, 1.5)
        guess = self.initial.solution[0].copy()
        guess[1, 1] = high
        other = self.ports.solve(self.arc._law(2.7), 1, seed=guess)
        with patch.object(self.ports, "solve", return_value=other):
            with self.assertRaisesRegex(ArithmeticError, "local branch"):
                self.arc.intersect(left, right, 2.7)


class LocalTurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arc, points = check.steps(0.02, length=0.12)
        cls.initial, cls.left, cls.right = points[0], points[-2], points[-1]
        cls.amplitude, cls.maximum = check.turning_point()
        cls.target = cls.maximum - 1e-4

    def test_strict_hidden_pair_matches_closed_form_in_both_directions(self):
        self.assertLess(max(self.left.ky, self.right.ky), self.target)
        reverse = self.arc.start(self.right.ky, self.right.solution, sign=1)
        back = self.arc.advance(reverse, 0.02)
        for start, end, increasing in ((self.left, self.right, True), (reverse, back, False)):
            with self.subTest(increasing=increasing):
                hits, depth, steps = check.refine_turn(self.arc, start, end, self.target)
                self.assertEqual(len(hits), 2)
                self.assertLessEqual(depth, 5)
                self.assertLessEqual(steps, 62)
                self.assertGreater(hits[0].tangent[-1], 0)
                self.assertLess(hits[1].tangent[-1], 0)
                roots = [p.solution[0][1, 1].real for p in hits]
                self.assertEqual(roots[0] < roots[1], increasing)
                for a, (lo, hi) in zip(
                    sorted(roots), [(1.1, self.amplitude), (self.amplitude, 1.5)], strict=True
                ):
                    exact = brentq(lambda x: stiffness(x) - self.target, lo, hi)
                    self.assertAlmostEqual(a, exact, delta=1e-8)

    def test_insufficient_budget_and_unattainable_stiffness(self):
        for k, levels in [(self.target, 1), (self.maximum + 1e-4, 3)]:
            with self.assertRaisesRegex(ArithmeticError, "Unresolved pair"):
                check.refine_turn(self.arc, self.left, self.right, k, levels=levels)

    def test_invalid_budget_and_unrelated_bracket(self):
        for levels in (0, True, 1.5, 11):
            with self.assertRaises(ValueError):
                check.refine_turn(self.arc, self.left, self.right, self.target, levels=levels)
        for a, k in [(self.initial, self.target), (self.left, self.left.ky), (self.left, np.nan)]:
            with self.assertRaises(ValueError):
                check.refine_turn(self.arc, a, self.right, k)

    def test_distinguishes_local_jump_from_other_failures(self):
        with patch.object(self.arc, "intersect", side_effect=SectionJump("too far")):
            with self.assertRaisesRegex(ArithmeticError, "Unresolved pair"):
                check.refine_turn(self.arc, self.left, self.right, self.target, levels=3)
        with patch.object(self.arc, "intersect", side_effect=ArithmeticError("changed slip")):
            with self.assertRaisesRegex(ArithmeticError, "changed slip"):
                check.refine_turn(self.arc, self.left, self.right, self.target, levels=3)


class RebuiltFieldsTests(unittest.TestCase):
    """An analytic H1 normal pulse with a statically compliant support."""

    def setUp(self):
        self.k = 5e6
        self.beta = 1e-3
        self.seed = self.root(self.beta)
        self.g = self.seed[0][0, 1].real + 0.1 * self.seed[1][0, 1].real
        self.source = self.arc(0.0)

    def root(self, beta):
        q = np.array([[0, -np.cos(beta)], [0, 1]], dtype=complex)
        dc = self.k * (sin(beta) - beta * np.cos(beta)) / pi
        harmonic = self.k * (beta - sin(beta) * np.cos(beta)) / pi
        return q, np.array([[0, dc], [0, harmonic]], dtype=complex), 1e-6 * q

    def arc(self, shift):
        free = 1e-6 * np.array([[0, self.g + shift], [0, 1]], dtype=complex)
        flex = 1e-6 * np.array([np.diag([0, 0.1]), np.zeros((2, 2))], dtype=complex)
        ports = joint.Ports(1.0, np.zeros(1), np.eye(2), free, flex)
        return StiffnessArc(ports, 1, 0.0, scale=0.018)

    def test_tiny_shift_breaks_frozen_history_but_correction_agrees_with_scalar_root(self):
        shift = 2e-9
        new = self.arc(shift)
        law = new._law(self.k)
        q, r, _ = self.seed
        frozen = q.copy()
        frozen[0, 1] += shift
        phase, duration = joint.switch_change(law, q, frozen)
        self.assertGreater(phase, 1e-6)
        self.assertGreater(duration, 1e-3)
        with self.assertRaisesRegex(ArithmeticError, "history"):
            joint.check_history(law, q, frozen)

        def equation(beta):
            x, force, _ = self.root(beta)
            return x[0, 1].real + 0.1 * force[0, 1].real - self.g - shift

        beta = brentq(equation, 0.0009, 0.0011, xtol=1e-15)
        corrected = new.replay(self.source, self.k, self.seed)
        q1, r1, _ = corrected.solution
        expected = self.root(beta)
        np.testing.assert_allclose(q1, expected[0], rtol=0, atol=2e-14)
        np.testing.assert_allclose(r1, expected[1], rtol=0, atol=1e-11)
        self.assertLess(np.max(abs(q1 - q)), 2e-11)
        self.assertGreater(np.max(abs(r1 - r)), 3e-8)
        self.assertLess(corrected.force_error, 1e-10)
        self.assertLess(joint.switch_change(law, q, q1)[0], 2e-8)

    def test_invalid_old_probe_fails_before_force_correction(self):
        new = self.arc(2e-9)
        q, r, y = self.seed
        with (
            patch.object(new.ports, "polish") as polish,
            self.assertRaisesRegex(ArithmeticError, "recovered motion"),
        ):
            new.replay(self.source, self.k, (q, r, y + 2e-12))
        polish.assert_not_called()

    def test_incompatible_model_or_large_change_is_not_a_restart(self):
        def variant(**changes):
            fields = {**vars(self.source.ports), **changes}
            return StiffnessArc(joint.Ports(**fields), 1, 0.0, scale=0.018)

        for key in ("hz", "mass", "p"):
            new = variant(**{key: getattr(self.source.ports, key) + 0.01})
            with self.assertRaisesRegex(ValueError, "configuration"):
                new.replay(self.source, self.k, self.seed)
        new = StiffnessArc(self.source.ports, 1, 1.0, scale=0.018)
        with self.assertRaisesRegex(ValueError, "preload"):
            new.replay(self.source, self.k, self.seed)
        with self.assertRaisesRegex(ValueError, "operator"):
            self.arc(-6e-7).replay(self.source, self.k, self.seed)
        with self.assertRaisesRegex(ValueError, "operator"):
            variant(flex=1.01 * self.source.ports.flex).replay(self.source, self.k, self.seed)

    def test_far_probe_rejected_even_when_contact_is_unchanged(self):
        def two_sectors(extra):
            a = self.source.ports
            free = np.pad(a.free, ((0, 0), (0, 2)))
            free[1, -1] = extra
            flex = np.pad(a.flex, ((0, 0), (0, 2), (0, 0)))
            ports = joint.Ports(1.0, np.zeros(2), np.eye(2, 4), free, flex)
            return StiffnessArc(ports, 1, 0.0, scale=0.018)

        q, r, y = self.seed
        with self.assertRaisesRegex(ArithmeticError, "physical probes"):
            two_sectors(2e-13).replay(two_sectors(0.0), self.k, (q, r, np.pad(y, ((0, 0), (0, 2)))))
