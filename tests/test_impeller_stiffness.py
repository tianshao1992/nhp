"""Pressure history, accepted steps and failure boundaries for the TD-13 study."""

import unittest
from unittest.mock import Mock

import numpy as np

from nhp.analysis import contact_cycle
from nhp.forces import Friction
from nhp.local import SolverError
from research.mistuning import impeller_joint as joint
from research.mistuning.impeller_stiffness import force_tail, path


class StiffnessTests(unittest.TestCase):
    def setUp(self):
        self.ports = joint.Ports(
            1.0,
            np.zeros(1),
            np.eye(2),
            1e-6 * np.array([[0.0, 0.0], [2j, 6.0]]),
            1e-6 * np.stack([np.eye(2), np.eye(2)]),
        )

    def test_half_wave_uses_incremental_dc(self):
        law = Friction((0, 1), 1.0, 1.0, 1.0, 0.3, integration="event")
        q = np.array([[0, -1], [0, 1]], complex)
        r = np.array([[0, 1 / np.pi - 1], [0, 0.5]], complex)
        expected = np.sqrt((1 / 8 - 1 / np.pi**2) / (5 / 4 - 2 / np.pi))
        self.assertAlmostEqual(force_tail(contact_cycle(law, q), r), expected)

    def test_between_samples_contact_is_invisible_on_uniform_grid(self):
        law = Friction((0, 1), 1.0, 1.0, 0.0, 0.3, integration="event")
        phi, eps = np.pi / 4096, 1e-9
        q = np.array([[0, -1 + eps], [0, np.exp(-1j * phi)]])
        # Integrate the short symmetric pulse with the phase origin at its peak.
        a = 2 * np.arcsin(np.sqrt(eps / 2))
        x, w = np.polynomial.legendre.leggauss(12)
        v = eps - 2 * np.sin(a * x / 2) ** 2
        dc = a * (w @ v) / (2 * np.pi)
        first = a * (w @ (v * np.cos(a * x))) / np.pi
        r = np.array([[0, dc], [0, first * np.exp(-1j * phi)]])
        cycle = contact_cycle(law, q)
        self.assertAlmostEqual(cycle.normal_peak, eps, delta=1e-14)
        self.assertAlmostEqual(force_tail(cycle, r), 0.999982, delta=1e-6)
        self.assertEqual(joint.sampled_check(law, q, r, 4096)[1], 0.0)

    def test_closed_form_reaches_the_same_equilibrium(self):
        targets = [5, 50, 500]
        cold = list(path(self.ports, 1, 20, targets, mode="direct"))
        seeded = list(path(self.ports, 1, 20, targets, mode="stick"))
        for a, b in zip(cold, seeded, strict=True):
            self.assertEqual(a.start, "free")
            self.assertEqual(b.start, "stick")
            for x, y in zip(a.solution, b.solution, strict=True):
                np.testing.assert_allclose(x, y, atol=1e-8)
        self.assertEqual(next(path(self.ports, 1, 0, [5], mode="stick")).start, "free")

    def test_bisect_in_log_space_without_storing_failed_state(self):
        def solve(law, h, seed):
            if seed is not None and law.ky > 2.1 * seed:
                raise SolverError(Mock(message="step"))
            return (law.ky, None, None)

        self.ports.solve = solve
        fixed = list(path(self.ports, 1, 4.0, [1, 4], mode="fixed"))
        self.assertEqual(fixed[-1].failure, "step")
        trials = list(path(self.ports, 1, 4.0, [1, 4]))
        self.assertEqual([r.ky for r in trials], [1, 4, 2, 4])
        self.assertEqual([r.failure for r in trials], ["", "step", "", ""])
        self.assertEqual(len(list(path(self.ports, 1, 4.0, [1, 4], min_step=0.4))), 2)

    def test_predictor_rescales_only_normal_and_retries_unmodified_solution(self):
        from unittest.mock import patch

        first = np.array([[0.0, -1.0], [0.5j, 1.0 + 2j]])
        self.ports.solve = Mock(
            side_effect=[(first, None, None), ArithmeticError("limit"), (first, None, None)]
        )
        with patch(
            "research.mistuning.impeller_stiffness.newton_seed", return_value=first * 0.25
        ) as predict:
            trials = list(path(self.ports, 1, 4.0, [1.0, 4.0], mode="predict"))
        self.assertEqual([t.start for t in trials], ["free", "predict", "previous"])
        self.assertEqual(trials[1].failure, "limit")
        np.testing.assert_array_equal(predict.call_args.args[-1], first * [1.0, 0.25])
        self.assertIs(self.ports.solve.call_args.kwargs["seed"], first)

    def test_failed_force_correction_does_not_advance_the_seed(self):
        seeds = []

        def solve(law, h, seed):
            seeds.append(seed)
            if len(seeds) == 2:
                raise ArithmeticError("step")
            return (law.ky, None, None)

        def polish(law, result):
            if len(seeds) == 3:
                raise ArithmeticError("changed events")
            return (2 * result[0], None, None)

        self.ports.solve = solve
        self.ports.polish = polish
        trials = list(path(self.ports, 1, 4.0, [1, 4], polish=True))
        self.assertEqual(seeds[:4], [None, 2, 2, 2])
        self.assertEqual(trials[2].failure, "force correction: changed events")
        self.assertIsNone(trials[2].solution)
        self.assertAlmostEqual(trials[3].ky, np.sqrt(2))
        self.assertEqual(trials[-1].solution[0], 8.0)

    def test_full_field_failure_is_visible_in_the_driver(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from unittest.mock import patch

        from research.mistuning import impeller_stiffness as run

        law = Friction((0, 1), 1.0, 5.0, 20.0, 0.3, integration="event")
        result = self.ports.solve(law, 1)
        trials = [run.Attempt(k, "stick", 0.0, result) for k in 5 * np.logspace(0, 6, 25)]
        argv = [
            "study",
            "unused",
            "--verify-final",
            "--order",
            "1",
            "--preload",
            "20",
            "--samples",
            "32",
        ]
        out = StringIO()
        with (
            patch("sys.argv", argv),
            patch.object(joint.Ports, "from_fields", return_value=self.ports),
            patch.object(joint, "structure", return_value=(None, None)),
            patch.object(joint, "verify", side_effect=ArithmeticError("bad recovery")),
            patch.object(run, "path", return_value=trials),
            redirect_stdout(out),
            self.assertRaisesRegex(SystemExit, "Unresolved.*5000000"),
        ):
            run.main()
        self.assertIn("field rejected bad recovery", out.getvalue())

    def test_first_failure_and_invalid_paths(self):
        self.ports.solve = Mock(side_effect=ArithmeticError("unresolved"))
        self.assertEqual(len(list(path(self.ports, 1, 4.0, [5, 50]))), 1)
        self.assertEqual(len(list(path(self.ports, 1, 4.0, [5, 50], mode="direct"))), 2)
        for p, k in ((-1, [5]), (1, [5, 5]), (1, [5, 0]), (1, [np.inf]), (1, [])):
            with self.assertRaises(ValueError):
                list(path(self.ports, 1, p, k))
        self.ports.solve = Mock(side_effect=ValueError("bad input"))
        with self.assertRaisesRegex(ValueError, "bad input"):
            list(path(self.ports, 1, 4.0, [5]))
