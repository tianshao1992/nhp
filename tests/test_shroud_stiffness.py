"""Installed joint on a fixed-frequency stiffness path."""

import unittest
from dataclasses import replace
from importlib import import_module

import numpy as np

stiff = import_module("papers.2003_friction_interface.stiffness")
mixed = import_module("papers.2003_friction_interface.mixed")


class StiffnessTests(unittest.TestCase):
    def test_large_stiffness_field_check_at_unchanged_displacement(self):
        raw, corrected = mixed.study(3, 128, [1e8])
        self.assertEqual(corrected["status"], "passed")
        self.assertEqual(corrected["slip_points"], 1)
        self.assertEqual(raw["axial_um"], corrected["axial_um"])
        self.assertLess(corrected["field_bound_N"], 1e-8)
        self.assertLess(corrected["force_change_N"], 1e-8)
        self.assertAlmostEqual(corrected["work_uJ"], 6.998879e-6, delta=1e-10)
        self.assertLess(corrected["reaction_N"], 0.01 * raw["reaction_N"])
        with self.assertRaises(ValueError):
            list(mixed.study(3, 64, [1e6, 1e5], extend_from=1e4))

    def test_log_column_includes_the_installed_shear_origin(self):
        _, model = stiff.specimen()
        path = stiff.StiffnessPath(model, stiff.OVERLAP)
        z = path.start().state
        dz = np.zeros_like(z)
        dz[-1] = 1e-5
        fd = (path.linearize(z + dz)[0] - path.linearize(z - dz)[0]) / 2e-5
        column = path.linearize(z)[2]
        np.testing.assert_allclose(column, fd, atol=1e-9)
        bare = path.mount(z[-1]).total.balance(model.ref)
        raw = model.law.kn * bare.linearize(z[:-1].reshape(path.shape)).partials["kn"]
        self.assertGreater(np.max(abs(raw.ravel() - fd)), 1e-3)

    def test_fold_pair_and_missed_sliding_on_two_roots(self):
        frames, model = stiff.specimen()
        # A cold, fully stuck predictor at the target does not converge.
        cold = replace(model, law=replace(model.law, kn=100))
        with self.assertRaises(ArithmeticError):
            stiff.response(stiff.assemble(cold, stiff.OVERLAP).total, model.ref)
        path = stiff.StiffnessPath(model, stiff.OVERLAP)
        points = list(path.trace(300, step=0.14))
        # Two of the three roots of each target share one step with a fold.
        near = list(stiff.stiffness_events(path.linearize, points, [265.8, 114.9365]))
        self.assertEqual([name for name, _ in near].count("k=114.9365"), 3)
        for k in (265.8, 114.9365):
            hits = [
                p for label, p in near if label != "fold" and abs(np.exp(p.state[-1]) - k) < 1e-7
            ]
            self.assertEqual(len(hits), 3)
            self.assertGreater(
                min(np.linalg.norm(a.state - b.state) for a, b in zip(hits, hits[1:])), 1e-5
            )
            self.assertLess(max(path.check(frames, p)["field_bound_N"] for p in hits), 1e-7)
        events = list(stiff.stiffness_events(path.linearize, points, [192]))
        self.assertEqual([k for k, p in events], ["k=192", "fold", "k=192", "fold", "k=192"])
        results = [path.check(frames, p) for k, p in events]
        np.testing.assert_allclose(
            [r["kn"] for r in results[1::2]], [265.90029, 114.93576], atol=1e-4
        )
        self.assertEqual([r["violation_N"] > 1e-6 for r in results[::2]], [True, True, False])
        self.assertLess(max(r["field_bound_N"] for r in results), 1e-7)
        refined = stiff.StiffnessPath(stiff.history.continuous(model), stiff.OVERLAP)
        seed = events[0][1].state
        n = np.zeros_like(seed)
        n[-1] = 1.0
        root = stiff.correct_section(refined.linearize, seed, n)
        row = refined.check(frames, root)
        self.assertEqual(row["slip_points"], 1)
        self.assertAlmostEqual(row["work_uJ"], 0.013841916, delta=1e-7)
