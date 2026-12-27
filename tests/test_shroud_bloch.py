"""Normal Floquet tests of the eight-sector alternating shroud orbit."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import pi, tau

import numpy as np

from papers.geometry import MESH
from papers.orbits import BN, FN, PN, folds, orbit

bloch = import_module("papers.2018_instability_boundary.bloch")


def single_mode():
    """Rounded open-shroud modes with a passive k=0 oscillator, no mesh needed."""
    frequencies = (2982.91, 2984.06, 2986.60, 2988.85, FN)
    jumps = (0, 8.468, 15.649, 20.448, BN)
    forces = (0, 0, 0, 0, PN * BN)
    return [
        bloch.Family(np.array([(tau * f) ** 2]), np.array([b]), np.array([load]))
        for f, b, load in zip(frequencies, jumps, forces)
    ]


class NormalBlochTests(unittest.TestCase):
    def test_passive_axisymmetric_limit_and_fold(self):
        base = bloch.Pair(single_mode(), 3240, 0)
        for d in (0.8, 1.55, 2.23, 2.99):
            q = base.orbit(d)
            ref = orbit(3240, d)
            np.testing.assert_allclose(
                [q.p, q.phase, q.dp_dd], [ref.p, ref.phase, ref.dp_dd], atol=1e-9
            )
            self.assertLess(q.defect, 1e-11)
        for ref in folds(3240):
            q = base.orbit(ref.d)
            self.assertLess(abs(q.dp_dd), 1e-8)
            self.assertLess(min(abs(base.spectrum(q.d) - 1)), 1e-9)
            with self.assertRaisesRegex(ValueError, "singular"):
                base.sensitivity(q)

    def test_transverse_growth_on_three_longitudinally_stable_orbits(self):
        rows = list(bloch.examples(single_mode()))
        self.assertEqual([r["order"] for r in rows], [1, 2, 1])
        for row in rows:
            self.assertLess(row["rho04"], 0.99)
            self.assertGreater(row["gain"], 1.001)
            self.assertLess(row["spectrum_error"], 1e-10)
            self.assertLess(row["closure"], 1e-9)
            self.assertLess(row["action_error"], 1e-5)
            self.assertAlmostEqual(row["gain"], row["multiplier"], delta=1e-6)
            self.assertAlmostEqual(row["drho_dp"], row["fd_drho_dp"], delta=1e-5)

    def test_conjugate_pair_and_invalid_base_orbit(self):
        one, three = [bloch.Pair(single_mode(), 3240, r) for r in (1, 3)]
        for d in (0.8, 1.55, 2.75):
            np.testing.assert_allclose(
                np.sort_complex(one.spectrum(d)), np.sort_complex(three.spectrum(d)), atol=1e-10
            )
        with self.assertRaisesRegex(ValueError, "base orbit"):
            one.orbit(1.5)
        with self.assertRaises(ValueError):
            one.half(pi)
        with self.assertRaises(ValueError):
            bloch.Pair(single_mode(), 0, 0)
        with self.assertRaises(ValueError):
            bloch.Pair(single_mode(), 3240, 0).at_preload(0.30, 1.6, 1.8)

    @unittest.skipUnless(
        MESH.is_file() and find_spec("skfem"), "needs cached H8 mesh and scikit-fem"
    )
    def test_h8_transverse_edges_are_not_longitudinal_folds(self):
        families = bloch.normal_modes(8)
        rows = list(bloch.boundaries(families, 3140))
        self.assertEqual([(r["order"], r["entering"]) for r in rows], [(2, True), (2, False)])
        np.testing.assert_allclose([r["p_N"] for r in rows], [0.1921, 0.1224], atol=4e-4)
        for row in rows:
            self.assertGreater(abs(row["dp_dd"]), 0.03)
            self.assertLess(row["rho04"], 0.99)
            self.assertAlmostEqual(row["real"], 1, delta=1e-9)
            self.assertLess(abs(row["imag"]), 1e-9)


symmetry = import_module("papers.2018_instability_boundary.symmetry")


class BrokenSymmetryTests(unittest.TestCase):
    def test_event_jacobian_includes_a_wrapped_closure(self):
        model = symmetry.SplitOrbit(single_mode(), split_odd=True)
        split, x = model.trace()[-5]
        self.assertGreater(x[model.size + 4], tau)
        arcs = list(model.arcs(x))
        self.assertFalse(arcs[0][2][2])
        self.assertAlmostEqual(sum(a[-1] for a in arcs), tau, delta=1e-12)
        r, j = model.equations(x, split=split)
        self.assertLess(max(abs(r)), 1e-11)
        h = 1e-6
        fd = np.column_stack(
            [
                (
                    model.equations(x + h * v, split=split)[0]
                    - model.equations(x - h * v, split=split)[0]
                )
                / (2 * h)
                for v in np.eye(len(x))
            ]
        )
        np.testing.assert_allclose(j, fd, atol=5e-8, rtol=1e-7)
        with self.assertRaisesRegex(ValueError, "either"):
            model.equations(x, split=split, preload=0.16)
        x[model.size + 4] = x[model.size + 3]
        with self.assertRaisesRegex(ValueError, "opening and closure"):
            model.equations(x, split=split)

    def test_two_families_approach_both_transverse_crossings(self):
        for odd in (False, True):
            model = symmetry.SplitOrbit(single_mode(), split_odd=odd)
            for long in (False, True):
                offsets = []
                for h in (0.01, 0.02):
                    y = model.predict(h, long=long)
                    x = model.correct(y, split=h)
                    offsets.append(x[model.size - 1] - y[model.size - 1])
                self.assertAlmostEqual(offsets[1] / offsets[0], 4, delta=0.05)
                self.assertEqual(offsets[0] > 0, long or odd)

    def test_distinct_orbits_and_full_ring_stability(self):
        narrow = []
        ring, targets, rows = symmetry.study(single_mode(), narrow=narrow)
        self.assertEqual([r["unstable_count"] for r in narrow], [0, 1, 0])
        self.assertTrue(all(r["alternating_rho"] < 1 for r in narrow))
        self.assertGreater(narrow[0]["even_difference_um"], 4)
        self.assertLess(narrow[1]["even_difference_um"], 0.15)
        self.assertGreater(narrow[2]["even_difference_um"], 0.25)
        even, both = rows
        for r in rows:
            self.assertLess(r["closure"], 1e-9)
            self.assertLess(r["action_error"], 1e-5)
            self.assertGreater(r["even_difference_um"], 3)
        self.assertEqual([r["unstable_count"] for r in rows], [3, 0])
        self.assertLess(even["odd_difference_um"], 1e-10)
        self.assertAlmostEqual(both["even_difference_um"], both["odd_difference_um"], delta=1e-7)
        self.assertGreater(even["rho"], 1.04)
        self.assertLess(both["rho"], 0.99)
        _, phase = targets["alternating"]
        aligned = {k: symmetry.align(ring, z, 0.16, phi, phase) for k, (z, phi) in targets.items()}
        for k, count in (("alternating", 1), ("even", 4), ("both", 4)):
            self.assertEqual(len(np.unique(aligned[k].round(7), axis=0)), count)
        for k in ("alternating", "even"):
            self.assertGreater(min(np.linalg.norm(aligned[k] - aligned["both"][0], axis=1)), 0.1)
        # The half-period adjustment is essential for odd spatial shifts.
        np.testing.assert_allclose(aligned["both"][0], aligned["both"][3], atol=1e-9)
