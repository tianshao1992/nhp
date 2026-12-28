"""Petrov extensions. Independent limits first, cached H8 regression when available."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from papers.geometry import MESH

transient = import_module("papers.2003_time_domain_friction.fem")
calibration = import_module("papers.2012_friction_measurement.fem")
micro = import_module("papers.2018_microslip_damping.fem")
surface = import_module("papers.2020_blade_root_joint.fem")


class ContactTests(unittest.TestCase):
    def test_separation_clears_shear_and_preload_is_compensated(self):
        f = transient.reaction(
            np.array([0.0, -3.0, 9.0, 0.0]), np.zeros(4), np.array([0.1, 0.0]), 0.5, 0.30
        )
        np.testing.assert_allclose(f, [0, -0.5, 0.15, 0])

    def test_identification_requires_slip(self):
        for p in (0.5, 1.0):
            x, shear = calibration.loop(p, 0.42, 0.15)
            np.testing.assert_allclose(calibration.identify(x, shear, p), [0.42, 0.15], atol=1e-12)
            x, shear = calibration.loop(p, 0.42, 0.15, stroke=0.1)
            with self.assertRaisesRegex(ValueError, "slip"):
                calibration.identify(x, shear, p)

    def test_parallel_sliders_conserve_resultant_but_not_work(self):
        for n in (1, 16, 64):
            k, limits = micro.sliders(n)
            self.assertAlmostEqual(n * k, 0.10)
            self.assertAlmostEqual(sum(limits), 0.30 * 2.276475)
            work = micro.loss(5, k, limits)
            if n == 1:
                self.assertEqual(work, 0)
            else:
                self.assertGreater(work, 0.60)
            self.assertAlmostEqual(micro.cycle(5, k, limits, 512)[2], work, delta=5e-4)

    def test_area_averaging_and_load_transfer_are_adjoint(self):
        cls = surface.distributed.HarmonicMap
        eye = np.eye(9)
        term = cls(0, eye, eye, eye, np.ones(9), np.ones(9), np.column_stack([np.ones(9), eye]))
        [m], area = surface.aggregate([term], [0.2, 0.3, 0.5], [0, 0, 1])
        np.testing.assert_allclose(area, [0.5, 0.5])
        np.testing.assert_allclose(m.b @ np.ones(9), 1)
        np.testing.assert_allclose(m.response[:, 0], 1)
        np.testing.assert_allclose(m.response[:, 1:], m.b.T)
        with self.assertRaises(ValueError):
            surface.aggregate([term], [0.2, -0.2, 1.0], [0, 0, 1])

    def test_retry_retains_original_nonconvergence(self):
        attempts = [
            RuntimeError("No convergence, last residual 0.01 um"),
            (dict(samples=64), None, None),
        ]
        with (
            patch.object(surface.distributed, "maps", return_value=([], [1])),
            patch.object(surface, "groups", return_value=([0],)),
            patch.object(surface.distributed, "solve", side_effect=attempts) as solver,
        ):
            [row] = surface.compare(2860, [(3, 1, 64)], retry=True)
            self.assertIn("0.01 um", row["first_failure"])
            self.assertEqual([c.args[2].samples for c in solver.call_args_list], [64, 64])
            self.assertEqual([c.kwargs for c in solver.call_args_list], [{}, {"newton": True}])
            self.assertEqual(row["iteration"], "Newton")

    def test_retry_keeps_non_iteration_errors(self):
        with (
            patch.object(surface.distributed, "maps", return_value=([], [1])),
            patch.object(surface, "groups", return_value=([0],)),
            patch.object(
                surface.distributed, "solve", side_effect=RuntimeError("unclosed history")
            ) as solver,
        ):
            with self.assertRaisesRegex(RuntimeError, "unclosed history"):
                list(surface.compare(2810, [(3, 1, 64)], retry=True))
            self.assertEqual(solver.call_count, 1)

    @unittest.skipUnless(
        find_spec("skfem") and MESH.is_file(), "needs cached H8 mesh and scikit-fem"
    )
    def test_fixed_grid_four_patch_equilibrium(self):
        # The Anderson failure varies with BLAS. Check the target, never require a failure.
        from nhp.forces.jenkins import Law

        for hz, target in [(2810, 7.127547344), (2860, 6.275231598)]:
            terms, area = surface.distributed.maps(hz, 1)
            reduced, weights = surface.aggregate(terms, area, surface.groups()[1])
            row, *_ = surface.distributed.solve(
                reduced, weights, Law(0.22, 0.10, 3, 0.30, 64), newton=True
            )
            self.assertAlmostEqual(row["axial_um"], target, delta=2e-8)
            self.assertEqual(row["samples"], 64)
            self.assertLess(row["energy_error_uJ"], 1e-6)
            self.assertLess(row["jump_error_um"], 2e-9)

    @unittest.skipUnless(
        find_spec("skfem") and MESH.is_file(), "needs cached H8 mesh and scikit-fem"
    )
    def test_chirp_work_and_release_under_refinement(self):
        system = transient.pair(12)
        coarse = transient.sweep(system, 5000, 0.05, 0.30)[-1]
        _, _, _, shear, normal, fine = transient.sweep(system, 10000, 0.05, 0.30)
        self.assertLess(fine["balance_uJ"], 1e-7)
        self.assertLess(np.max(abs(shear) - 0.30 * normal), 1e-10)
        self.assertTrue(0.30 < fine["open_fraction"] < 0.40)
        self.assertAlmostEqual(coarse["max_jump_um"], fine["max_jump_um"], delta=0.15)
        self.assertAlmostEqual(fine["max_jump_um"], 31.40, delta=0.02)

    @unittest.skipUnless(
        find_spec("skfem") and MESH.is_file(), "needs cached H8 mesh and scikit-fem"
    )
    def test_patch_refinement_reveals_local_opening(self):
        rows = list(surface.compare(2800, [(0.105, 3, 128)]))
        self.assertEqual([r["points"] for r in rows], [1, 4, 16])
        self.assertEqual([r["open_points"] for r in rows], [0, 2, 4])
        self.assertLess(max(r["fe_error_N"] for r in rows), 1e-7)
        self.assertLess(max(r["energy_error_uJ"] for r in rows), 1e-7)
