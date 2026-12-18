"""Two-tangent contact checks. Mesh-independent controls plus a cached H8 regression."""

import unittest
from importlib import import_module
from importlib.util import find_spec

import numpy as np

from nhp.forces.jenkins import Law, project
from papers.geometry import MESH

distributed = import_module("papers.2019_anisotropic_response.fem")
HarmonicMap, maps, solve = distributed.HarmonicMap, distributed.maps, distributed.solve


def repeated_ports():
    """两个同位移接触点 / Splitting one contact into two coincident points preserves work."""
    b = np.tile(np.eye(3), (2, 1))
    c = np.diag([10.0, 20.0, 30.0])
    terms = []
    for h in range(4):
        w = 100 * h
        z = (1e6 - w**2) * np.eye(3) + 1j * w * c
        f = np.array([0.8, 0.5, 1.0]) * (h == 1)
        field = np.linalg.solve(z, np.column_stack([f, b.T]))
        terms.append(HarmonicMap(w, z, c, b, f, np.eye(3)[2], field))
    return terms


class DistributedTests(unittest.TestCase):
    def test_two_tangents_share_one_coulomb_radius(self):
        # Circular elastic path, unit friction radius. The continuous slip
        # solution leads by acos(1 / radius) and dissipates 2π sqrt(radius²−1).
        radius = 1.2
        q = np.zeros((1, 3, 3))
        q[0, 1, 1] = q[0, 2, 2] = radius
        force, opening, slip, closure = project(q, Law(1, 1, 1, 1, samples=128, method="chord"))
        self.assertEqual(opening[0], 0)
        self.assertTrue(slip[0])
        self.assertLess(closure[0], 1e-10)
        work = np.pi * radius * (force[0, 2, 1] - force[0, 1, 2])
        self.assertAlmostEqual(work, 2 * np.pi * np.sqrt(radius**2 - 1), delta=0.005)

    def test_split_preserves_slip_liftoff_and_work(self):
        terms = repeated_ports()
        law = Law(0.22, 0.10, 0.1, 0.30)
        area = np.array([0.25, 0.75])
        one, _, _ = solve(terms, area, law, lumped=True)
        two, open_fraction, work = solve(terms, area, law)
        self.assertEqual(two["slip_points"], 2)
        self.assertTrue(0 < one["open_area_time"] < 1)
        self.assertGreater(one["work_uJ"], 0)
        np.testing.assert_allclose(open_fraction, one["open_area_time"], atol=1e-9)
        np.testing.assert_allclose(work, area * one["work_uJ"], atol=1e-9)
        self.assertAlmostEqual(two["axial_um"], one["axial_um"], places=9)
        self.assertLess(two["energy_error_uJ"], 1e-8)

    def test_locked_matches_direct_dynamic_stiffness(self):
        terms = repeated_ports()
        row, _, work = solve(terms, [0.25, 0.75], Law(0.22, 0.10, 100, 0.30))
        # 已知 SI 动刚度 / Convert N/µm to N/m before the direct solve.
        locked = terms[1].z + 1e6 * np.diag([0.22, 0.10, 0.10])
        u = np.linalg.solve(locked, terms[1].load)
        self.assertAlmostEqual(row["axial_um"], 1e6 * abs(u[2]), places=11)
        self.assertEqual((row["open_points"], row["slip_points"]), (0, 0))
        np.testing.assert_allclose(work, 0, atol=1e-12)
        with self.assertRaises(ValueError):
            solve(terms, [1, 1], Law(0.22, 0.10, 100, 0.30))

    @unittest.skipUnless(
        find_spec("skfem") and MESH.is_file(),
        "requires scikit-fem and the cached NDCSI4 mesh",
    )
    def test_eo4_local_separation_and_slip(self):
        terms, area = maps(2800)
        for p, metric in ((0.105, "open_points"), (4.6, "slip_points")):
            with self.subTest(preload=p):
                law = Law(0.22, 0.10, p, 0.30, 128)
                one, _, _ = solve(terms, area, law, lumped=True)
                many, _, _ = solve(terms, area, law)
                self.assertEqual(one[metric], 0)
                self.assertEqual(many[metric], 4)
                self.assertLess(many["fe_error_N"], 1e-7)
                self.assertLess(many["jump_error_um"], 2e-9)
                self.assertLess(many["energy_error_uJ"], 1e-7)
                if p == 0.105:
                    self.assertAlmostEqual(many["open_max"], 0.117, delta=0.002)
                else:
                    self.assertAlmostEqual(many["work_uJ"], 0.965, delta=0.01)
