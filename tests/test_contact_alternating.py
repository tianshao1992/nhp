"""Independent two-leg shooting near the period-doubling boundary."""

import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from nhp.fem import ContactHarmonics
from research.sparse_solvers import contact_adaptive as study
from research.sparse_solvers.contact_adaptive import compare, wide_orders
from research.sparse_solvers.contact_alternating import flip, pair
from research.sparse_solvers.contact_branch import CASES
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_shooting import SIZE
from research.sparse_solvers.contact_survey import intersections, scan


class AlternatingTests(unittest.TestCase):
    def test_first_order_recovery_preserves_failures_and_does_not_extrapolate(self):
        seed = np.zeros((480, 2), complex)
        seed[1, 1] = 1e-4

        def section(solver, half, k, d, a, **options):
            d = d.copy()
            d[1, 1] = a
            return (45 if a < 1e-5 else 46), d

        def solve(solver, model, half, k, initial, policy, *, method, **options):
            row = dict(
                k=k, method=method, order=607, accepted=True, seed_error=options["seed_error"]
            )
            return row, [], initial

        with (
            TemporaryDirectory() as folder,
            redirect_stdout(StringIO()),
            patch.object(ContactHarmonics, "solve", side_effect=ArithmeticError("lost seed")),
            patch.object(study, "section", side_effect=section),
            patch.object(study, "solve_path", side_effect=solve),
        ):
            decisions = study.frequency_paths(
                Path(folder), CASES[31], seed, {"test": (45.5, 44)}, retry_seed=True
            )
        self.assertEqual(len(decisions), 10)
        self.assertEqual(
            [r["method"] for r, _, _ in decisions if r["accepted"]], ["section", "odd", "wide"]
        )
        self.assertTrue(all(row["seed_error"] == "lost seed" for row, _, _ in decisions))
        self.assertIn("bracketing", decisions[-1][0]["error"])

    def test_wide_grid_and_worst_of_two_time_checks(self):
        orders = wide_orders(1631)
        self.assertEqual(orders[0], 1631)
        self.assertEqual(orders[3], 3263)
        step = SimpleNamespace(modes=("open", "positive"), starts=(0, 0.5))
        d = np.zeros((4, 2), complex)
        d[1, 0] = 1e-5
        out = SimpleNamespace(displacement=d)
        ref = SimpleNamespace(
            displacement=-d,
            radius=0.95,
            flow_radius=0.95,
            fd_radius=0.95,
            events=(("open", np.pi), ("positive", np.pi + 0.5)),
        )
        other = SimpleNamespace(**vars(ref))
        refs = [ref, other]
        self.assertEqual(compare(step, out, refs)["stability"], "stable")
        other.fd_radius = 1.01
        self.assertEqual(compare(step, out, refs)["stability"], "unresolved")
        other.displacement = -d
        other.displacement[2, 1] = 2e-7
        self.assertFalse(compare(step, out, refs)["verified"])
        with self.assertRaisesRegex(ArithmeticError, "incomplete"):
            compare(step, out, [ref])
        other.displacement[2, 1] = np.nan
        with self.assertRaisesRegex(ArithmeticError, "Nonfinite"):
            compare(step, out, refs)

    def test_scaled_jacobian_including_squared_amplitude(self):
        n = SIZE + 3
        rng = np.random.default_rng(714)
        matrix = rng.normal(size=(n, n))

        def match(x):
            return matrix @ x + x**3, matrix + np.diag(3 * x**2)

        cycle = SimpleNamespace(match=match)
        p = rng.normal(size=n)
        z = np.r_[rng.normal(size=2 * n), 0.04]

        def evaluate(y):
            return pair(cycle, y[:-1], y[-1], p)

        r, jac = evaluate(z)
        m, v = np.split(z[:-1], 2)
        first = match(m + 0.2 * v)[0]
        first[:SIZE] += 0.4 * v[:SIZE]
        np.testing.assert_allclose(r[:n] + 0.2 * r[n:-1], first, atol=1e-12)
        step = 1e-5
        for delta in np.eye(len(z)):
            diff = evaluate(z + step * delta)[0] - evaluate(z - step * delta)[0]
            np.testing.assert_allclose(diff / (2 * step), jac @ delta, atol=2e-8)
        with self.assertRaisesRegex(ArithmeticError, "positive"):
            pair(cycle, z[:-1], 0, p)

    def test_chain_from_single_period_to_an_independent_double_return(self):
        case = replace(CASES[31], omega=1.44, preload=0.13, step=0.001)
        solver = ContactHarmonics(*chain(4))
        points = list(scan(solver, case, (10, 65), 1600))
        k = 45.65655
        orbit = intersections(solver, case, points, k)[2]
        chart = flip(case, orbit, k)
        self.assertAlmostEqual(chart.k, 45.656544957, delta=1e-8)
        left, right = chart.section(0.0003), chart.section(0.001)
        with self.assertRaisesRegex(ValueError, "outside"):
            chart.fixed(chart.k, left, right)
        z = chart.fixed(k, left, right)
        ref = chart.reference(k, z, 63)
        self.assertAlmostEqual(ref.radius, 0.999996712, delta=1e-7)
        self.assertLess(ref.fd_radius, 1.0)
        self.assertLess(ref.closure, 1e-9)
        self.assertAlmostEqual(np.linalg.norm(ref.displacement[1::2]), 1.446e-5, delta=2e-8)
        # The two discarded cuts must still be inside the long open intervals.
        bad = z.copy()
        bad[SIZE * len(chart.modes)] = chart.start - 0.01
        with self.assertRaisesRegex(ArithmeticError, "section"):
            chart.join(k, bad)
        bad = z.copy()
        bad[-1] = 0
        with self.assertRaisesRegex(ArithmeticError, "distinct"):
            chart.join(k, bad)
