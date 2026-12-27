"""Correct a port fold using the same arclength controller as the dense system."""

import unittest
from dataclasses import replace

import numpy as np
import torch

from nhp.fem import ContactHarmonics
from nhp.harmonic.receptance import _pairs
from research.sparse_solvers.contact_branch import (
    CASES,
    SCALE,
    _Path,
    check_orders,
    correct,
    trace,
)
from research.sparse_solvers.contact_harmonics import chain


class PortBranchTests(unittest.TestCase):
    def test_frequency_and_cache_use_the_actual_state(self):
        solver = ContactHarmonics(*chain(4))
        case = replace(CASES[7], omega=1.41, preload=0.12)
        out = correct(solver, case.law(10), 7, None, omega=case.omega)
        path = _Path(solver, case)
        y = torch.from_numpy(np.r_[_pairs(out.displacement), SCALE * np.log(10.0)])[None]
        self.assertLess(path.equations(y, False)[0].abs().max(), 1e-10)
        cached = path.projection
        path.equations(y.clone(), True)
        self.assertIs(cached, path.projection)
        for col in (-1, 5):
            y[0, col] += 1e-12
            path.equations(y, True)
            self.assertIsNot(cached, path.projection)
            cached = path.projection

    def test_stiffness_column_and_displacement_tangent(self):
        solver = ContactHarmonics(*chain(4))
        case = CASES[7]
        path = _Path(solver, case)
        out = correct(solver, case.law(10), 7, None)
        y = torch.from_numpy(np.r_[_pairs(out.displacement), SCALE * np.log(10.0)])[None]
        residual, jac = path.equations(y, True)
        self.assertLess(residual.abs().max(), 1e-10)
        for direction in (
            torch.cos(torch.arange(y.numel(), dtype=y.dtype)),
            torch.eye(y.numel(), dtype=y.dtype)[-1],
        ):
            step = direction * 1e-8
            plus = path.equations(y + step, False)[0]
            minus = path.equations(y - step, False)[0]
            torch.testing.assert_close((plus - minus) / 2e-8, jac @ direction, rtol=1e-6, atol=2e-8)

    def test_two_crossings_pass_field_and_energy_checks(self):
        case = CASES[7]
        rows, roots = trace(case)
        self.assertGreater(max(row["k"] for row in rows), case.target)
        self.assertLessEqual(rows[-1]["k"], case.target)
        self.assertLessEqual(max(row["norm"] for row in rows), 1e-11)
        checks = check_orders(case, roots, [])
        self.assertTrue(all(row["passed"] for row in checks))
        self.assertGreater(checks[0]["separation"], 1e-6)
        self.assertGreater(checks[0]["slip"], 1.5 * checks[1]["slip"])
