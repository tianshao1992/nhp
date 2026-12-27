"""Odd-amplitude predictors must resolve the alternating component separately."""

import csv
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from nhp.fem import ContactHarmonics
from nhp.harmonic.receptance import _pairs
from research.sparse_solvers import contact_amplitude as study
from research.sparse_solvers.contact_branch import CASES, SCALE, _Path, forcing
from research.sparse_solvers.contact_family import check_double
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.contact_replay import _fit_double


def branch(a):
    d = np.zeros((4, 2), complex)
    d[1, 0] = 1j * a
    d[2, 1] = 2 - a * a
    return 1 + a * a, d


class AmplitudeExperimentTests(unittest.TestCase):
    def test_predict_modulo_a_shift_of_one_forcing_period(self):
        left, right = branch(0.3), branch(-0.1)
        k, expected = branch(0.2)
        np.testing.assert_allclose(study.predict(k, left, right), expected, atol=1e-14)
        padded = np.pad(expected, ((0, 2), (0, 0)))
        self.assertEqual(study.relative_change(padded, branch(-0.2)[1]), 0)
        padded[4, 0] = 0.002
        self.assertAlmostEqual(study.relative_change(padded, expected), 0.01)
        for invalid in (branch(0), branch(0.25), left):
            with self.assertRaises(ValueError):
                study.predict(k, left, invalid)
        right[1][1] = right[1][1, ::-1]
        with self.assertRaisesRegex(ArithmeticError, "shape"):
            study.predict(k, left, right)

    def test_keep_drive_at_physical_frequency_and_differentiate_log_stiffness(self):
        with self.assertRaises(ValueError):
            forcing(1, drive=2)
        case = replace(CASES[31], omega=0.72, order=7, preload=0.13)
        path = _Path(ContactHarmonics(*chain(4)), case, drive=2)
        np.testing.assert_array_equal(np.flatnonzero(path.eq.free.reshape(-1, 4).any(axis=1)), [2])
        d = np.zeros((8, 2), complex)
        d[1], d[2] = [0.08, 0.04j], [0.12j, 0.1]
        z = torch.from_numpy(np.r_[_pairs(d), SCALE * np.log(10)])[None]
        _, jac = path.equations(z, True)
        step = torch.zeros_like(z)
        step[:, -1] = 1e-8
        diff = path.equations(z + step, False)[0] - path.equations(z - step, False)[0]
        torch.testing.assert_close(jac[:, :, -1], diff / (2e-8), atol=1e-7, rtol=1e-7)

    def test_matrix_free_stiffness_column_includes_normal_mean_and_stick_memory(self):
        case = replace(CASES[31], omega=0.72, order=7, preload=0.13)
        solver = ContactHarmonics(*chain(4))
        dense = _Path(solver, case, drive=2)
        fast = study._KrylovSection(solver, case, 3)
        d = np.zeros((8, 2), complex)
        d[0], d[1], d[2] = [0.005, 0.013], [0.08, 0.04j], [0.12j, 0.1]
        for k in (10, 13):
            z = torch.from_numpy(np.r_[_pairs(d), SCALE * np.log(k)])[None]
            r, jac = dense.equations(z, True)
            residual, action = fast.equations(z, True)
            torch.testing.assert_close(residual, r, atol=1e-12, rtol=0)
            torch.testing.assert_close(action.column, jac[0, :, -1], atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(jac[0, :, :-1] @ action.solve(r[0]), r[0], atol=1e-9, rtol=0)

    def test_separate_stability_from_the_accuracy_of_the_orbit(self):
        events = (("open", 0), ("elastic", 3))
        _, d = branch(0.1)
        ref = SimpleNamespace(
            fit_method="lm",
            lm_step=0,
            fit_step=0,
            events=events,
            displacement=d.copy(),
            closure=0,
            flow_error=0,
            radius=1 - 1e-8,
            flow_radius=1 - 1e-8,
            fd_radius=1 + 1e-8,
        )
        out = SimpleNamespace(displacement=d)
        with patch("research.sparse_solvers.contact_family.replay", return_value=ref):
            row = check_double(None, 1, out, events)
            self.assertTrue(row["verified"])
            self.assertEqual(row["stability"], "unresolved")
            ref.fd_radius = 1 - 1e-8
            ref.displacement[2, 1] += 0.0011
            failed = check_double(None, 1, out, events)
            self.assertFalse(failed["verified"])
            self.assertEqual(failed["stability"], "unresolved")
            self.assertAlmostEqual(failed["error_over_odd"], 0.011)

    def test_neutral_shooting_retries_from_the_seed_despite_a_tiny_residual(self):
        # The residual is 1e-13 at x=0. The missing correction is still 1e-4.
        cycle = SimpleNamespace(match=lambda x: (1e-9 * (x - 1e-4), np.array([[1e-9]])))
        seed = np.array([2e-4])
        with patch("research.sparse_solvers.contact_replay._fit", return_value=np.zeros(1)):
            result, method, first, step = _fit_double(cycle, seed)
            self.assertEqual(method, "hybr")
            self.assertAlmostEqual(first, 1e-4)
            self.assertLess(step, 1e-12)
            np.testing.assert_allclose(result, 1e-4)
            with patch("research.sparse_solvers.contact_replay.root") as retry:
                retry.return_value.x = np.zeros(1)
                with self.assertRaisesRegex(ArithmeticError, "shooting correction"):
                    _fit_double(cycle, seed)
                self.assertIs(retry.call_args.args[1], seed)

    def test_singular_shooting_is_unresolved_even_at_zero_residual(self):
        cycle = SimpleNamespace(match=lambda x: (np.zeros_like(x), np.zeros((1, 1))))
        with self.assertRaisesRegex(ArithmeticError, "shooting correction"):
            _fit_double(cycle, np.zeros(1))

    def test_failed_section_keeps_control_and_breaks_confirmation_chain(self):
        k, seed = branch(0.2)

        def section(solver, half, k, d, a):
            if half.order == 5:
                raise ArithmeticError("missing section")
            x, u = branch(a)
            return x, np.pad(u, ((0, len(d) - len(u)), (0, 0)))

        def fixed(solver, model, half, k, initial):
            status = "unresolved" if half.order == 7 else "stable"
            return dict(verified=half.order != 9, stability=status), initial

        with (
            TemporaryDirectory() as tmp,
            patch.object(study, "section", section),
            patch.object(study, "fixed", fixed),
            redirect_stdout(StringIO()),
        ):
            folder = Path(tmp)
            study.compare(folder, CASES[31], seed, [k], [3, 5, 7, 9, 11, 13], [0.3, 0.1])
            with (folder / "comparison.csv").open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 12)
        self.assertIn("missing section", rows[3]["error"])
        self.assertEqual(rows[5]["across"], "")
        passed = [(r["order"], r["method"]) for r in rows if r["confirmed"] == "True"]
        self.assertEqual(passed, [("5", "fixed"), ("13", "fixed"), ("13", "amplitude")])
