"""Contact events and independent plastic dissipation on the three-DOF specimen."""

import unittest
from importlib import import_module
from unittest.mock import patch

import numpy as np

case = import_module("papers.2003_friction_interface.friction_shooting")
PHASE = 4.074252972624263
SEED = np.array([-0.401947, -0.429849, -0.443828, -0.087225, 0.430900, 0.622645])


class EventShootingTests(unittest.TestCase):
    def test_three_distinct_periodic_responses(self):
        # Rounded H15 guesses on different all-open sections, same forcing.
        guesses = [
            (4.393321, [-0.601124, -0.345833, -0.196318, -0.118672, 0.539497, 0.717273]),
            (3.485204, [-0.865227, -0.735896, -0.677170, -0.030957, 0.189264, 0.219382]),
            (3.411573, [-0.429449, -0.639587, -0.767440, -0.022778, 0.114267, 0.241569]),
        ]
        events = case.Events(case.Replay(50))
        for (phase, seed), amplitude, stable in zip(
            guesses, [0.079248, 0.259959, 0.220717], [True, False, True], strict=True
        ):
            _, row = events.solve(seed, phase)
            self.assertLess(row["closure_um"], 1e-8)
            self.assertEqual(row["arcs"], 3)
            self.assertAlmostEqual(row["normal_um"], amplitude, places=5)
            self.assertEqual(row["radius"] < 1, stable)
            self.assertGreater(row["slip_work_uJ"], 0.01)
            self.assertAlmostEqual(row["work_uJ"], row["slip_work_uJ"], places=8)
            self.assertLess(row["balance_uJ"], 1e-8)

    def test_replay_corrects_without_sampling_slide(self):
        model = case.Replay(192)
        initial, replay = model.solve(SEED, PHASE, 2048, eps=1e-6)
        self.assertEqual(replay["slip"], 0)
        event = case.Events(model)
        x, row = event.solve(initial, PHASE)
        self.assertAlmostEqual(row["radius"], 3.23755, places=4)
        self.assertLess(abs(row["radius"] - replay["radius"]), 0.004)
        self.assertGreater(row["slip_work_uJ"], replay["work_uJ"])
        self.assertLess(row["slip_rad"], 6e-5)
        y, arcs = event.cycle(x, PHASE)
        self.assertAlmostEqual(y[10], PHASE + 2 * np.pi, places=10)
        self.assertTrue(all(PHASE < a < b < c < y[10] and dt > 0 for a, b, c, dt in arcs))

    def test_high_stiffness_refinement_and_tiny_sliding_arc(self):
        model = case.Replay(1e4)
        seed = [-0.417482, -0.439275, -0.454257, -0.355305, 0.354921, 0.580754]
        x, row = case.Events(model).solve(seed, PHASE)
        fine = case.Events(model, panels=96, rtol=1e-12, tail=1e-7)
        _, check = fine.solve(x, PHASE, eps=5e-7)
        self.assertLess(check["tail_rad"], row["tail_rad"] * 0.11)
        self.assertAlmostEqual(check["slip_rad"], 1.1713e-7, delta=1e-10)
        self.assertAlmostEqual(check["slip_work_uJ"], 0.0001107468, delta=1e-9)
        self.assertAlmostEqual(row["work_uJ"], check["slip_work_uJ"], delta=1e-9)
        self.assertAlmostEqual(row["radius"], check["radius"], delta=2e-5)

    def test_two_h5_guesses_can_land_on_the_same_orbit(self):
        # Different forcing phases, both converge to the high-work stable orbit.
        model = case.Replay(50)
        a = [-0.63740249, -0.70349256, -0.75536603, -0.00910371, 0.05861605, 0.08501070]
        b = [-0.40969066, -0.64139626, -0.83929017, 0.01178774, -0.04466184, 0.03556165]
        guesses = [
            (model, a, 3.2888548092268146, 0.254342, 0.037142),
            (model, b, 3.1906800388021335, 0.232506, 0.033094),
            (model, np.zeros(6), 0.0, 0.0, 0.0),
        ]
        with patch.object(case, "seeds", return_value=guesses):
            first, second, failed, end = case.study(harmonics=5)
        self.assertEqual(first["duplicate_of"], "")
        self.assertEqual(second["duplicate_of"], first["seed"])
        self.assertLess(second["event_distance"], 1e-8)
        self.assertGreater(first["move_um"], 0.2)
        self.assertIn("open", failed["failure"])
        self.assertIn("found 0", end["failure"])

    def test_alignment_across_period_cut_and_phase_wrapping(self):
        event = case.Events(case.Replay(192))
        closures = []
        y, _ = event.cycle(SEED, PHASE, closures=closures)
        z, _ = event.cycle(SEED, PHASE - 2 * np.pi)
        np.testing.assert_allclose(y, z, rtol=0, atol=1e-10)
        a = np.asarray(closures)
        self.assertEqual(len(a), 3)
        self.assertEqual(case.closure_distance(a, np.roll(a, 1, axis=0)), 0)
        self.assertEqual(case.closure_distance(a, a[1:]), np.inf)
        self.assertGreater(case.closure_distance(a, a[::-1]), 0.01)

    def test_reject_closed_section_and_unmodelled_motion(self):
        model = case.Replay(192)
        events = case.Events(model)
        with self.assertRaisesRegex(ArithmeticError, "open"):
            events.cycle(np.zeros(6), PHASE)
        model.delta = np.array([0.15, 10.0])
        with self.assertRaisesRegex(ArithmeticError, "open"):
            events.cycle(SEED, PHASE)
        model.delta = np.array([-10.0, -10.0])
        response = np.linalg.solve(
            model.K - np.eye(3) + 1j * model.D, model.drive * np.exp(1j * PHASE)
        )
        with self.assertRaisesRegex(ArithmeticError, "No closure"):
            events.solve(np.r_[response.real, -response.imag], PHASE)

    def test_invalid_controls_and_collapsed_perturbations(self):
        model = case.Replay(192)
        events = case.Events(model)
        for bad in [dict(panels=3), dict(panels=8.5), dict(rtol=0), dict(tail=0), dict(tail=0.1)]:
            with self.assertRaises(ValueError):
                case.Events(model, **bad)
        with self.assertRaises(ValueError):
            case.Events(case.Replay(50, mu=0))
        for phase in [np.inf, 1j, [1.0]]:
            with self.assertRaises(ValueError):
                events.cycle(SEED, phase)
        for bad in [SEED[:4], np.full(6, np.nan), SEED + 1j]:
            with self.assertRaises(ValueError):
                events.cycle(bad, PHASE)
        for bad in [dict(until=50), dict(step=0)]:
            with self.assertRaises(ValueError):
                next(case.study(**bad))
        with self.assertRaisesRegex(ValueError, "resolvable"):
            model.solve(SEED, PHASE, 1024, eps=1e-19)
        with self.assertRaisesRegex(ValueError, "resolvable"):
            events.solve(SEED, PHASE, eps=1e-19)


class LocalContactTests(unittest.TestCase):
    # Rounded three-arc guess, not a converged solution.
    phase = 4.07
    seed = np.array([-0.42, -0.44, -0.45, -0.39, 0.34, 0.58])

    def test_stiff_contact_uses_elapsed_phase_and_checks_work(self):
        controls, eps = case.accuracy(True)
        model = case.Replay(1e8)
        with self.assertRaisesRegex(ArithmeticError, "friction radius"):
            case.Events(model, **controls).solve(self.seed, self.phase, eps=eps)
        obj = case.Events(model, local_contact=True, **controls)
        x, row = obj.solve(self.seed, self.phase, eps=eps)
        self.assertEqual(row["arcs"], 3)
        self.assertLess(row["closure_um"], 1e-8)
        self.assertLess(row["balance_uJ"], 1e-10)
        self.assertAlmostEqual(row["work_uJ"], 1.09079341e-8, delta=1e-13)
        self.assertAlmostEqual(row["slip_work_uJ"], row["work_uJ"], delta=1e-13)
        self.assertAlmostEqual(row["normal_um"], 0.03173315, delta=1e-6)
        self.assertAlmostEqual(row["radius"], 2.5309253, delta=2e-4)
        # Independent short-time integration, not subtraction of full phases.
        self.assertAlmostEqual(row["slip_rad"], 1.20052105e-13, delta=2e-18)
        durations = []
        y, times = obj.cycle(x, self.phase, durations=durations)
        self.assertEqual(len(durations), 3)
        self.assertEqual(min(durations), row["slip_rad"])
        self.assertAlmostEqual(y[10], self.phase + 2 * np.pi, places=10)
        for duration, (a, b, c, tail) in zip(durations, times, strict=True):
            self.assertTrue(self.phase < a < b < c < y[10])
            self.assertTrue(0 < tail < duration)
            self.assertLess(abs(duration - (c - b)), 3 * np.spacing(c))

    def test_local_coordinates_keep_the_resolution_limit(self):
        controls, eps = case.accuracy(True)
        event = case.Events(case.Replay(2e8), local_contact=True, **controls)
        with self.assertRaisesRegex(ArithmeticError, "too short"):
            event.solve(self.seed, self.phase, eps=eps)
        with self.assertRaises(ValueError):
            case.Events(case.Replay(1e8), local_contact="false")

    def test_local_replay_matches_resolved_physical_states(self):
        model = case.Replay(1e6)
        a = case.Events(model, rtol=1e-12)
        b = case.Events(model, rtol=1e-12, local_contact=True)
        old, new = [], []
        y, t = a.cycle(self.seed, self.phase, closures=old)
        z, s = b.cycle(self.seed, self.phase, closures=new)
        self.assertEqual(len(t), 3)
        np.testing.assert_allclose(y[:6], z[:6], atol=1e-9, rtol=0)
        np.testing.assert_allclose(old, new, atol=1e-9, rtol=0)
        np.testing.assert_allclose(t, s, atol=1e-9, rtol=0)
        self.assertAlmostEqual(y[11], z[11], delta=1e-12)

    def test_elapsed_phase_has_one_floor_across_the_period_cut(self):
        # Rounded initial states on the open arc on either side of phase zero.
        # The same event otherwise has absolute phases near 12.55 or 6.27.
        controls, _ = case.accuracy(True)
        cuts = [
            (2 * np.pi - 0.002, [-0.27316, 0.54826, 0.73668, -1.06367, -0.21113, 0.02092]),
            (0.002, [-0.27740, 0.54741, 0.73676, -1.05584, -0.21216, 0.01797]),
        ]
        for phase, state in cuts:
            with self.subTest(phase=phase):
                resolved = case.Events(case.Replay(1e8), local_contact=True, **controls)
                dt = []
                resolved.cycle(state, phase, durations=dt)
                self.assertEqual(len(dt), 3)
                self.assertGreater(min(dt), 64 * np.spacing(4 * np.pi))
                self.assertAlmostEqual(min(dt), 1.2005e-13, delta=2e-17)
                short = case.Events(case.Replay(1.04e8), local_contact=True, **controls)
                with self.assertRaisesRegex(ArithmeticError, "too short"):
                    short.cycle(state, phase)
