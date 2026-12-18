"""Two-tangent contact checks. Mesh-independent controls plus a cached H8 regression."""

import unittest
from importlib.util import find_spec

import numpy as np

from examples.shroud.distributed import HarmonicMap, maps, solve
from research.blade_contact.jenkins import Law
from research.shroud.mesh import OUT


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
        find_spec("skfem") and (OUT / "simple_blade_disc.inp").is_file(),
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
