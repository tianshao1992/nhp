"""Independent checks for a moving stability boundary and a doubled forcing basis."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nhp.analysis import AdaptiveContact
from nhp.analysis.contact_cycle import _inspect
from research.sparse_solvers.contact_branch import CASES, Point
from research.sparse_solvers.contact_family import (
    alternating_seed,
    doubled_orbit,
    stability_crossing,
)
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_order import _work
from research.sparse_solvers.contact_replay import integrate
from research.sparse_solvers.contact_shooting import SIZE, _Cycle


class FamilyTests(unittest.TestCase):
    def test_verify_both_sides_and_reject_swapped_or_missing_branches(self):
        points = [Point(1, None, 1, 0), Point(5, None, -1, 0)]

        def run(change):
            def sample(k):
                a = k / 3
                row = dict(
                    k=k,
                    verified=True,
                    radius=a,
                    flow_radius=a,
                    fd_radius=a,
                    modes="open negative",
                    shape=np.array([1.0, k / 10]),
                )
                rows = [row, dict(row, shape=np.array([3.0, 2.0]))]
                if 3 < k < 3.02:
                    change(rows)
                return rows

            return stability_crossing(sample, points, (2.0, 4.0), 0)

        self.assertAlmostEqual(run(lambda rows: None)["k"], 3.0)
        for change in (
            lambda rows: rows.reverse(),
            lambda rows: rows.pop(),
            lambda rows: rows[1].update(verified=False),
            lambda rows: rows[0].update(fd_radius=0.99),
            lambda rows: rows[0].update(modes="open positive"),
        ):
            with self.assertRaises(ArithmeticError):
                run(change)
        points.insert(1, Point(3, None, 0, 0, "max"))
        with self.assertRaisesRegex(ValueError, "turn"):
            run(lambda rows: None)

    def test_drive_derivative_and_open_cut(self):
        case = CASES[31]
        half = _Cycle(case.law(10), 0.7, 0, ["open", "positive", "open"], drive=2)
        y = np.zeros(SIZE)
        left, right, h = 0.6, 0.8, 1e-6
        _, _, dl, _ = half.segment(0, y, left, right)
        fd = (half.segment(0, y, left + h, right)[0] - half.segment(0, y, left - h, right)[0]) / (
            2 * h
        )
        np.testing.assert_allclose(fd, dl, atol=1e-8)
        with self.assertRaisesRegex(ValueError, "open section"):
            integrate(y, 0, 10, case=case)
        with self.assertRaisesRegex(ValueError, "perturbation"):
            alternating_seed(case, 10, None, perturbation=0)

    def test_repeated_orbit_doubles_work_but_is_not_a_new_family(self):
        case = CASES[31]
        fe, ports, loads = chain(4)
        x = np.zeros((16, 8), complex)
        x[1, 0] = 0.1j
        x[2, 1] = 0.15

        def power(z, m):
            d = ports.T.dot(z.T).T
            cycle, _ = _inspect(case.law(10), d)
            out = SimpleNamespace(x=z, displacement=d, reaction=np.zeros_like(d))
            return _work(fe, loads, case.omega / m, np.array([1, -1j]), out, cycle, drive=m), out

        original, _ = power(x, 1)
        twice = np.zeros((32, 8), complex)
        twice[::2] = x
        repeated, out = power(twice, 2)
        self.assertNotEqual(original["drive"], 0)
        for key in ("drive", "damping"):
            self.assertAlmostEqual(repeated[key], 2 * original[key])
        policy = AdaptiveContact((31, 63, 95))
        answer = (dict(accepted=True, failed_order=None), [], out)
        with patch("research.sparse_solvers.contact_family.solve_path", return_value=answer):
            with self.assertRaisesRegex(ArithmeticError, "odd harmonics"):
                doubled_orbit(None, None, case, 10, out.displacement, policy)

    def test_only_retry_a_failed_correction_with_available_history(self):
        policy = AdaptiveContact((31, 63, 95, 127, 159))
        failure = (dict(accepted=False, failed_order=63, error="step failed"), [], None)
        for n, expected in ((32, 1), (96, 2)):
            with patch(
                "research.sparse_solvers.contact_family.solve_path", return_value=failure
            ) as solve:
                with self.assertRaisesRegex(ArithmeticError, "step failed"):
                    doubled_orbit(None, None, CASES[31], 10, np.zeros((n, 2)), policy)
                self.assertEqual(solve.call_count, expected)
                self.assertEqual(solve.call_args.args[2].order, n - 1)
