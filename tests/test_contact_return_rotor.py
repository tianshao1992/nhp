"""Mistuned shroud cycle, moving-event tangent and an independently stepped replay."""

import unittest
from importlib.util import find_spec

import numpy as np

from papers.geometry import MESH
from research.mistuning.contact import EO4, SCATTER, Structure
from research.mistuning.contact_return import (
    KN,
    KT,
    MU,
    Basis,
    Cycle,
    Modes,
    Orbit,
    fold,
    gain,
    newmark,
    same_sequence,
)


class GuardTests(unittest.TestCase):
    def setUp(self):
        ports = np.zeros((8, 3, 2))
        ports[:, 0, 0] = 1
        ports[:, 1, 1] = 1
        modes = Modes(np.full(2, (2 * np.pi) ** 2), ports.reshape(-1, 2), ports.reshape(-1, 2))
        self.c = Cycle(modes, 1.0, np.ones(8), 0.0, ("open",) * 8)
        z = np.zeros(self.c.size + 3)
        z[-1] = 1
        z[:2] = [0.2, -1 / KN]
        z[2:4] = [0.1, 1.0]
        self.z = z

    def test_recontact_starts_with_zero_shear_and_detects_a_tie(self):
        s, z = self.c, self.z
        guard, reset = s.switch(0, "open", "elastic")
        self.assertAlmostEqual(guard @ z, 0)
        self.assertAlmostEqual((reset + s.elastic[0]) @ z, 0)
        s.check_switch(0, "open", "elastic", z, KN)
        z[2] = MU * KN / KT
        for mode in ("elastic", "positive"):
            with self.assertRaisesRegex(ArithmeticError, "Competing"):
                s.check_switch(0, "open", mode, z, KN)
        z[2] += 1e-3
        s.check_switch(0, "open", "positive", z, KN)

    def test_release_retains_signed_normal_traction(self):
        s, z = self.c, self.z
        z[1] = 0.1
        for mode, sign in (("positive", 1), ("negative", -1)):
            z[2] = sign * MU * KN / KT
            guard, reset = s.switch(0, mode, "elastic")
            self.assertAlmostEqual(guard @ z, 0.0)
            self.assertAlmostEqual((reset + s.elastic[0]) @ z, sign * MU * (s.trial[0] @ z))
        with self.assertRaisesRegex(ArithmeticError, "Grazing"):
            s.check_switch(0, "positive", "elastic", z, 0)

    def test_overlapping_switches_are_not_a_valid_differentiable_schedule(self):
        orbit = Orbit(
            self.z[: self.c.size], np.array([1.0, 1.0]), ((0, "positive"), (1, "positive"))
        )
        with self.assertRaisesRegex(ArithmeticError, "Overlapping"):
            self.c.propagate(orbit)
        with self.assertRaises(ValueError):
            self.c.shoot(orbit, steps=0)
        with self.assertRaises(ValueError):
            newmark(self.c, orbit.initial, 0)

    def test_transition_order_is_local_to_each_contact(self):
        a, b, c = (0, "open"), (3, "elastic"), (0, "negative")
        orbit = Orbit(self.z, np.arange(3.0), (a, b, c))
        from types import SimpleNamespace

        self.assertTrue(same_sequence(orbit, SimpleNamespace(transitions=(b, a, c))))
        self.assertFalse(same_sequence(orbit, SimpleNamespace(transitions=(c, b, a))))
        self.assertFalse(same_sequence(orbit, SimpleNamespace(transitions=(a, b))))


@unittest.skipUnless(
    find_spec("skfem") and MESH.is_file(), "requires cached NDCSI4 H8 mesh and scikit-fem"
)
class ReturnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Structure(SCATTER)
        cls.basis = Basis(cls.model, 48)
        cls.modes = cls.basis.project(48)
        cls.p = np.full(8, 0.5)

    def test_restart_with_separation_and_directional_derivative(self):
        p = self.p
        anchor = self.model.condense(3380, 3).solve(p)
        low = self.model.condense(3290, 3).solve(p, seed=anchor.state.q)
        initial = np.pad(low.state.q, ((0, 0), (0, 12), (0, 0), (0, 0)))
        hb, cycle, orb = self.modes.seed(3290, p, initial)
        shot = cycle.shoot(orb)
        self.assertLess(shot.error, 1e-9)
        self.assertAlmostEqual(shot.radius, 0.983114, places=5)
        self.assertEqual(len(shot.orbit.changes), 24)
        x = shot.orbit.initial
        naive = newmark(cycle, x, 2048, locate=False)
        replay = newmark(cycle, x, 2048)
        self.assertTrue(same_sequence(shot.orbit, replay))
        self.assertLess(max(abs(x - replay.end)), max(abs(x - naive.end)) / 20)
        self.assertLess(replay.work_error, 1e-5)
        self.assertLess(max(abs(replay.amplitude - hb.amplitude)), 2e-4)
        d = np.random.default_rng(42).normal(size=cycle.size)
        d /= np.linalg.norm(d)
        step = 1e-6
        diff = (cycle.perturb(shot.orbit, step * d) - cycle.perturb(shot.orbit, -step * d)) / (
            2 * step
        )
        self.assertLess(max(abs(diff - shot.matrix @ d)), 1e-6)
        self.assertGreater(max(abs(diff - shot.frozen @ d)), 1e-4)

    def test_normal_seed_finds_an_unstable_periodic_solution(self):
        a = self.model.condense(3240, 3)
        low = a.solve(self.p)
        seed = low.state.q.copy()
        seed[:, 1, 0, 1] = 4 * EO4
        other = a.solve(self.p, seed=seed)
        self.assertEqual(max(low.separation), 0)
        self.assertAlmostEqual(max(other.separation), 0.449975, places=5)
        _, cycle, orb = self.modes.seed(
            3240, self.p, np.pad(other.state.q, ((0, 0), (0, 12), (0, 0), (0, 0)))
        )
        shot = cycle.shoot(orb)
        self.assertAlmostEqual(shot.radius, 1.02883, places=4)
        lam, measured, error = gain(cycle, shot, steps=4096)
        self.assertGreater(measured, 1.02)
        self.assertLess(error, 1e-3)
        self.assertAlmostEqual(abs(lam), shot.radius, places=9)

    def test_fold_has_a_second_expanding_direction(self):
        from research.mistuning.contact_path import adjacent_roots

        _, outgoing = adjacent_roots(self.model, 3258.92, 3)
        result = fold(
            self.modes, 3258.92, self.p, np.pad(outgoing, ((0, 0), (0, 12), (0, 0), (0, 0)))
        )
        self.assertLess(abs(result.hz - 3258.92448), 2e-5)
        self.assertLess(result.singular, 1e-10)
        self.assertGreater(result.next_singular, 1e-3)
        self.assertLess(result.curvature, 0)
        self.assertGreater(result.shot.radius, 1.05)
        nearby = []
        for sign in (-1, 1):
            _, shot = result.fixed(-1e-6, sign)
            eig = np.linalg.eigvals(shot.matrix)
            nearby.append(sum(abs(eig) > 1 + 1e-7))
        self.assertEqual(sorted(nearby), [1, 2])
        with self.assertRaises(ValueError):
            result.fixed(1e-6, 1)
