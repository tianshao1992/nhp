"""Analytical sinusoidal start, eight sliders, no external FE fixture."""

import unittest
from math import tau

import numpy as np

from papers.disk import ALPHA, BETA
from research.mistuning.contact_return import (
    KN,
    Cycle,
    EventMismatch,
    Modes,
    Orbit,
    changed_joints,
    fourier_ports,
    newmark,
    same_sequence,
)
from research.mistuning.contact_window import _Stationary, grazing, inspect


def oscillator():
    """Two damped coordinates span cos and sin. Joint 1 grazes at θ=π before feedback."""
    hz = 1000.0
    w = tau * hz
    values = w**2 * np.array([2.0, 1.0])
    impedance = values - w**2 + 1j * w * (ALPHA + BETA * values)
    drive = 2e-5 * abs(impedance)
    linear = 1e6 * drive / impedance
    q = np.zeros((8, 2, 2, 2))
    angles = 0.31 * np.arange(8)
    q[:, 1, :, 0] = 4 * np.column_stack((np.sin(angles), np.cos(angles)))
    q[0, 1, 0, 1] = 0.5 / KN
    # Select measured coordinates analytically, then retain the nonzero reaction forces.
    rows = np.zeros((8, 3, 2))
    rows[0, 2] = drive
    rows[:, :2] = q[:, 1].transpose(0, 2, 1) @ np.linalg.inv(
        np.column_stack((linear.real, -linear.imag))
    )
    ports = rows.reshape(24, 2)
    return Modes(values, ports, ports), hz, np.full(8, 0.5), q


class GrazingTests(unittest.TestCase):
    def test_require_two_matching_grids_after_a_missed_slip(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import patch

        from research.mistuning.contact_inventory import inventory, replay_sequence

        labels = ((7, "positive"), (7, "open"))
        orbit = SimpleNamespace(initial=np.zeros(2), changes=labels)
        ok = SimpleNamespace(transitions=labels)
        miss = SimpleNamespace(transitions=labels[1:])
        with self.assertRaises(ValueError):
            inventory(None, [], 3222, 31, [96], max_steps=128)
        for limit, replays in [(None, [miss]), (32, [miss, ok]), (64, [miss, ok, miss])]:
            with (
                patch("research.mistuning.contact_inventory.newmark", side_effect=replays),
                redirect_stdout(StringIO()),
                self.assertRaises(EventMismatch),
            ):
                replay_sequence(None, orbit, 16, 3, max_steps=limit)
        log = StringIO()
        with (
            patch(
                "research.mistuning.contact_inventory.newmark",
                side_effect=[miss, ok, miss, ok, ok],
            ) as run,
            redirect_stdout(log),
        ):
            self.assertEqual(replay_sequence(None, orbit, 16, 3, max_steps=256), (256, ok))
        self.assertIn("Newmark-mismatch 16 joints (8,)", log.getvalue())
        self.assertEqual([call.args[2] for call in run.call_args_list], [16, 32, 64, 128, 256])
        self.assertTrue(all(call.args[1] is orbit.initial for call in run.call_args_list))

    def test_phase_registration_and_branch_change(self):
        from research.mistuning.contact_inventory import match

        phase = 3.172
        t = phase + tau * np.arange(32) / 32
        values = np.stack([1 + 2 * np.cos(3 * t), -3 * np.sin(t)], axis=-1)[:, None]
        q = fourier_ports(values, phase, 3)
        expected = np.zeros((1, 4, 2, 2))
        expected[0, 0, 0, 0], expected[0, 3, 0, 0], expected[0, 1, 1, 1] = 1, 2, -3
        np.testing.assert_allclose(q, expected, atol=1e-14)
        states = np.stack([expected.ravel(), -expected.ravel()])
        own, other = match(states, 0, q)
        self.assertLess(own, 1e-13)
        self.assertGreater(other, 7)
        with self.assertRaises(ArithmeticError):
            match(states, 1, q)
        with self.assertRaises(ValueError):
            fourier_ports(values, phase, 16)

    def test_locate_a_hidden_negative_minimum_without_a_predicted_joint(self):
        modes, f, p, q = oscillator()
        hit = grazing(modes, f, p, q, 0)
        ref = hit.cycle
        delta = 1e-7
        trial = Cycle(modes, hit.hz + delta, p, ref.phase, ref.modes)
        wrong = trial.shoot(hit.predict(delta, insert=False), steps=32, tol=2e-12)
        self.assertLess(wrong.error, 2e-12)
        with self.assertRaisesRegex(ArithmeticError, "normal extremum at joint 1"):
            trial.shoot(wrong.orbit, steps=32, tol=2e-12, extrema=True)
        accepted = trial.shoot(hit.predict(delta), steps=32, tol=2e-12, extrema=True)
        self.assertGreater(accepted.open_fraction[0], 0)

    def test_count_by_coefficients_and_reject_mismatched_section(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from research.mistuning.contact_inventory import intersections

        with TemporaryDirectory() as folder:
            file = Path(folder) / "branch.npz"
            z = np.zeros((3, 129))
            z[1, 1] = 1e-8
            z[2, 1] = 0.2
            np.savez(file, **{"3260.0": z, "3259.0": z})
            found = list(intersections([file, file], 3260, 3))
            self.assertEqual([i for _, i, _ in found], [0, 2])
            for f, h in ((3259, 3), (3260, 4)):
                with self.assertRaises(ValueError):
                    list(intersections([file], f, h))

    def test_replay_must_not_validate_a_missing_opening(self):
        from contextlib import redirect_stdout
        from dataclasses import replace
        from io import StringIO
        from unittest.mock import patch

        modes, f, p, q = oscillator()
        hit = grazing(modes, f, p, q, 0)
        cycle, shot = hit.fixed(1e-3)
        fine = newmark(cycle, shot.orbit.initial, 4096)
        self.assertEqual(changed_joints(shot.orbit, fine), ())
        self.assertLess(abs(fine.opening[0] - shot.open_fraction[0]), 1e-4)
        # A particular coarse grid can either miss or exaggerate a short opening.
        # Remove just the opening and recontact, independently of the section phase.
        events = list(fine.transitions)
        start = events.index((0, "open"))
        end = next(k for k in range(start + 1, len(events)) if events[k][0] == 0)
        del events[end], events[start]
        missing = replace(fine, transitions=tuple(events))
        self.assertEqual(changed_joints(shot.orbit, missing), (1,))
        with (
            patch("research.mistuning.contact_window.newmark", return_value=missing),
            redirect_stdout(StringIO()),
            self.assertRaises(EventMismatch),
        ):
            inspect(cycle, shot, 4096)

    def test_extra_normal_row_matches_a_directional_difference(self):
        modes, f, p, _ = oscillator()
        c = _Stationary(modes, f, p, 0.0, ("negative",) * 8)
        rng = np.random.default_rng(73)
        state = rng.normal(size=c.size + 1)
        state[-1] = 1.0
        d = rng.normal(size=state.size)

        def evaluate(z):
            o = Orbit(z[:-1], z[-1:], ((0, "negative"),))
            return c.propagate(o, sample=(0, c.trial[0]))[:2]

        r, j = evaluate(state)
        self.assertAlmostEqual(j[-1, -1], r[-2], places=11)
        eps = 1e-5
        fd = (evaluate(state + eps * d)[0][-1] - evaluate(state - eps * d)[0][-1]) / (2 * eps)
        self.assertAlmostEqual(j[-1] @ d, fd, places=9)
        o = Orbit(state[:-1], state[-1:], ((0, "negative"),))
        with self.assertRaises(ValueError):
            c.propagate(o, sample=(1, c.trial[0]))

    def test_sliding_graze_and_both_sides(self):
        modes, f, p, q = oscillator()
        saved = q.copy()
        g = grazing(modes, f, p, q, 0)
        np.testing.assert_array_equal(saved, q)
        self.assertLess(abs(g.hz - f) / f, 1e-4)
        self.assertAlmostEqual(g.acceleration, 0.5, places=4)
        self.assertLess(g.slope, 0)
        self.assertEqual(g.slip, "negative")
        self.assertLess(g.shot.error, 1e-10)
        _, closed = g.fixed(-1e-3)
        c, opened = g.fixed(1e-3)
        self.assertEqual(closed.open_fraction[0], 0.0)
        self.assertEqual(len(opened.orbit.times), len(closed.orbit.times) + 2)
        estimate = np.sqrt(-2 * g.slope * 1e-3 / g.acceleration) / np.pi
        self.assertLess(abs(opened.open_fraction[0] / estimate - 1), 0.01)
        replay = newmark(c, opened.orbit.initial, 4096)
        self.assertTrue(same_sequence(opened.orbit, replay))
        with self.assertRaises(ArithmeticError):
            g.fixed(1e-3, insert=False)
        # A very short excursion can pass all interior samples with the wrong event list.
        with self.assertRaisesRegex(ArithmeticError, "Sampled checks missed"):
            g.fixed(1e-7, insert=False, steps=32)
        with self.assertRaises(ValueError):
            g.fixed(0.0)
        offsets = [-1e-3, -2e-3, 1e-3, 2e-3]
        samples = list(g.follow(g.hz + np.array(offsets)))
        self.assertEqual(
            [len(t.orbit.times) for _, _, t in samples],
            [len(closed.orbit.times)] * 2 + [len(opened.orbit.times)] * 2,
        )

    def test_reject_an_unrelated_section(self):
        modes, f, p, q = oscillator()
        with self.assertRaises(ValueError):
            grazing(modes, f, p, q, 3)
        with self.assertRaises(ValueError):
            grazing(modes, f, p, q, 8)

    def test_permanent_stick_is_neutral_only_in_the_full_return(self):
        modes, f, p, q = oscillator()
        p[0] = 0.7
        modes.load.reshape(8, 3, 2)[7, 0] *= 0.01
        q[7, 1, :, 0] *= 0.01
        q[7, 0, 0, 0] = 0.02
        with self.assertRaisesRegex(ArithmeticError, "permanent"):
            modes.initial(f, p, q)
        c, orb = modes.initial(f, p, q, fixed_stick=True)
        shot = c.shoot(orb, tol=2e-12)
        self.assertEqual(shot.fixed_stick, (7,))
        self.assertAlmostEqual(shot.orbit.initial[-1], -0.002)
        self.assertAlmostEqual(shot.radius, 1.0)
        self.assertLess(max(abs(np.linalg.eigvals(shot.transverse))), 0.98)
        d = np.zeros(c.size)
        d[-1] = 0.001
        self.assertAlmostEqual(c.perturb(shot.orbit, d)[-1], -0.001)
        replay = newmark(c, shot.orbit.initial, 4096)
        self.assertTrue(same_sequence(shot.orbit, replay))
        self.assertAlmostEqual(replay.end[-1], -0.002)
