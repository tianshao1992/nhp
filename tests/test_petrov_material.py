"""Independent checks for the three 2019 FE analogues. Never download data from tests."""

import unittest
from importlib import import_module
from importlib.util import find_spec

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse

from papers import material
from papers.geometry import MESH

anisotropy = import_module("papers.2019_anisotropic_modes.fem")
statics = import_module("papers.2019_static_uncertainty.fem")
rubbing = import_module("papers.2019_high_energy_rubbing.fem")


class AnalogueTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("skfem"), "scikit-fem for the analytic cube patch test")
    def test_cubic_patch_energy_and_derivative(self):
        x = np.array(
            [
                [0.0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ]
        )
        cells = np.arange(8)[None, :]
        crystal = material.Crystal.assemble(x, cells, sparse.eye(24))
        angle = 0.177
        k, dk = crystal.evaluate(angle)
        # Evaluate the rotated engineering strains independently on a unit volume.
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        strain = np.array([[0.2, 0.3, -0.1], [0.3, 0.2, 0.5], [-0.1, 0.5, -0.3]])
        u = (x @ strain).ravel()
        local = rotation.T @ strain @ rotation
        normal = np.diag(local)
        shear = 2 * local[np.triu_indices(3, 1)]
        expected = material.C11 * (normal @ normal) + 2 * material.C12 * (
            normal @ np.roll(normal, 1)
        )
        expected += material.C44 * (shear @ shear)
        assert_allclose(u @ (k @ u), expected, rtol=1e-12)
        step = 1e-5
        direct = [material.rotated(x, cells, angle + h) for h in (-step, step)]
        fd = (direct[1] - direct[0]) / (2 * step)
        self.assertLess(sparse.linalg.norm(fd - dk) / sparse.linalg.norm(dk), 1e-8)
        self.assertLess(
            sparse.linalg.norm(k - crystal.evaluate(angle + np.pi / 2)[0]) / sparse.linalg.norm(k),
            1e-13,
        )

    def test_static_contact_switch(self):
        # 1D spring in parallel, both open and closed cases have exact solutions.
        k = sparse.csc_matrix([[statics.KN]])
        for load, u, n in ((2.0, 1.0, 1.0), (-2.0, -2.0, 0.0)):
            state, reaction, error = statics.static(k, np.array([load]), np.ones(1), overlap=0.0)
            assert_allclose(state, u / statics.KN)
            self.assertAlmostEqual(reaction, n)
            self.assertLess(error, 1e-12)

    def test_sobol_interaction_and_constant_guard(self):
        w = np.array([0.5, 0.5])
        x = np.array([-1.0, 1.0])
        y = 2 * x[:, None] + x + 3 * np.outer(x, x)
        r = statics.statistics(y, w)
        assert_allclose([r["S_width"], r["S_angle"], r["interaction"]], np.array([4, 1, 9]) / 14)
        with self.assertRaises(ValueError):
            statics.statistics(np.ones_like(y), w)

    def test_belt_heats_even_when_oscillatory_friction_vanishes(self):
        # Lossless real compliance isolates the prescribed belt work.
        port = rubbing.Port(1000.0, np.array([1.0, 2.0]), np.zeros(2), np.zeros(2))
        for speed in (-1.0, 1.0):
            r = rubbing.solve(port, speed, 1.0)
            self.assertAlmostEqual(r["axial_um"], 2.0)
            self.assertAlmostEqual(r["mean_um"], -speed * rubbing.MU)
            self.assertAlmostEqual(r["dynamic_work_uJ"], 0.0)
            self.assertAlmostEqual(r["heat_W"], rubbing.MU)
        stuck = rubbing.solve(port, 0.0, 2.0)
        self.assertAlmostEqual(stuck["axial_um"], 2 / (1 + 2 * rubbing.KT))
        self.assertAlmostEqual(stuck["heat_W"], 0.0)
        with self.assertRaises(ValueError):
            rubbing.solve(port, 1.0, 1.0, order=2)


@unittest.skipUnless(
    MESH.is_file() and find_spec("skfem"), "Requires cached H8 mesh and scikit-fem"
)
class H8Checks(unittest.TestCase):
    def test_mode_tangent_matches_aligned_eigenvectors(self):
        rows = anisotropy.compare(*anisotropy.sector())
        self.assertLess(rows[-1]["frequency_error"], 1e-6)
        self.assertLess(rows[-1]["shape_error"], 1e-6)
        self.assertGreater(rows[0]["shape_error"], 3.9 * rows[1]["shape_error"])
        self.assertAlmostEqual(rows[-1]["slope_Hz_rad"], 565.286, places=2)

    def test_static_mesh_perturbation_and_contact(self):
        summary, rows = statics.quadrature(3)
        self.assertEqual({r["reaction_N"] > 0 for r in rows}, {True, False})
        self.assertLess(max(r["residual_N"] for r in rows), 1e-8)
        self.assertAlmostEqual(summary[1]["mean_um"], 9.596633, places=5)
        self.assertGreater(summary[1]["S_width"], 0.01)

    def test_full_and_partial_sliding(self):
        port = rubbing.transfer(2697, 5)
        full = rubbing.solve(port, 2.0, 1.0)
        self.assertAlmostEqual(full["axial_um"], abs(port.flexibility[1]))
        self.assertAlmostEqual(full["mean_um"], -rubbing.MU * port.flexibility[0].real)
        self.assertAlmostEqual(full["heat_W"], 0.6)
        other = rubbing.solve(port, 0.5, 4.0)
        self.assertAlmostEqual(other["heat_W"], full["heat_W"])
        self.assertGreater(other["dynamic_work_uJ"], 30)
        self.assertLess(other["axial_um"], full["axial_um"] - 10)
        self.assertAlmostEqual(other["slip_heat_uJ"] * 2697e-6, other["heat_W"], places=5)
        partial = rubbing.solve(port, 0.1, 1.0)
        self.assertLess(partial["axial_um"], full["axial_um"])
        self.assertGreater(partial["dynamic_work_uJ"], 30.0)
        self.assertGreater(partial["belt_work_uJ"], 1.0)
        self.assertLess(partial["energy_error_uJ"], 1e-8)
