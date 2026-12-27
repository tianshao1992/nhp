"""H8 contact topology, frequency derivatives, field and energy recovery."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import tau

import numpy as np
from scipy.sparse import diags

from nhp.fem import refine_h8
from papers.disk import Modes, problem
from papers.full_order import Reference, columns, phasor, stationary
from papers.geometry import MESH, sector
from papers.response import amplitude, contact, peak_derivative, solve, trace


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1, 2)])
        self.cells = np.array([[0, 1, 4, 3, 6, 7, 10, 9], [4, 1, 2, 5, 10, 7, 8, 11]])

    def test_adjacent_faces_reversed_and_labels(self):
        x, cells, g = refine_h8(
            self.x, self.cells, 3, groups={"mid": [1, 4, 7, 10], "edge": [0, 6]}
        )
        self.assertEqual((len(x), len(cells)), (7 * 4 * 4, 54))
        np.testing.assert_array_equal(x[:12], self.x)
        np.testing.assert_allclose(x[g["mid"], 0], 1)
        self.assertEqual(len(g["mid"]), 16)
        self.assertEqual(len(g["edge"]), 4)
        self.assertEqual(set(g["mid"]), set(cells[:27].ravel()) & set(cells[27:].ravel()))
        # Positive Jacobians of all children, even for the rotated second parent.
        y, same, _ = refine_h8(x, cells, 1)
        np.testing.assert_array_equal(y, x)
        np.testing.assert_array_equal(same, cells)

    def test_coincident_faces_stay_disconnected(self):
        x = self.x[self.cells].reshape(-1, 3)
        y, cells, _ = refine_h8(x, np.arange(16).reshape(2, 8), 2)
        self.assertEqual(len(y), 54)
        self.assertEqual(len(np.unique(y, axis=0)), 45)
        self.assertFalse(set(cells[:8].ravel()) & set(cells[8:].ravel()))

    def test_reject_invalid_subdivision_or_labels(self):
        for n in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                refine_h8(self.x, self.cells, n)
        for nodes in ([-1], [12], [0.5], [[1]]):
            with self.assertRaises(ValueError):
                refine_h8(self.x, self.cells, 2, groups={"mid": nodes})

    def test_exact_frequency_derivatives_include_harmonic_number(self):
        s = Modes(diags([2.0, 1.0, 3.0]), diags([4e8, 5e8, 1e9]), np.eye(3), None, None, None)
        w = 4200.0
        for h in (0, 1, 3):
            u, (g, dg, ddg) = columns(s, h, w, "scipy")
            np.testing.assert_allclose(g, s.direct(h * w)[:2])
            np.testing.assert_allclose(s.dynamic(h * w) @ u, np.eye(3), atol=1e-14)
            delta = 0.01
            a, b = [columns(s, h, w + sign * delta, "scipy")[1] for sign in (-1, 1)]
            np.testing.assert_allclose([dg, ddg], (b - a)[:2] / (2 * delta), rtol=3e-7, atol=1e-17)
        with self.assertRaises(ValueError):
            columns(s, 1, w, "invalid")


@unittest.skipUnless(MESH.is_file() and find_spec("skfem"), "cached H8 and scikit-fem")
class NonlinearTests(unittest.TestCase):
    def test_fold_pair_and_bordered_sensitivity(self):
        study = import_module("papers.2018_instability_boundary.mesh_folds")
        hb = problem(0.31, h=7, count=48)
        turns = list(study.boundaries(hb, trace(hb, 2945, 3465, step=1.3)))
        centers = [r for r in turns if r["p_N"] == 0.31]
        self.assertEqual(len(turns), 34)
        np.testing.assert_allclose([r["Hz"] for r in centers], [3246.67362, 3218.22010], atol=2e-4)
        np.testing.assert_allclose([r["Hz_N"] for r in centers], [431.93255, 58.06407], atol=2e-4)
        self.assertEqual([r["curvature_sign"] for r in centers], [-1, 1])
        with self.assertRaises(ArithmeticError):
            list(study.boundaries(hb, []))

    def test_mass_area_and_distinct_crown_after_subdivision(self):
        x, cells, _, fe, t, _, crown, weights = sector(split=2)
        self.assertEqual((len(x), len(cells), t.shape[1]), (3409, 2424, 9702))
        self.assertEqual((len(weights), len(np.intersect1d(*crown))), (49, 0))
        self.assertAlmostEqual(weights.sum(), 1.0)
        self.assertAlmostEqual(fe.M.sum() / 3, 0.01619653768, places=10)

    def test_correct_peak_and_compare_preload_derivatives(self):
        hb = problem(2.276475)
        full, hz, q, check = stationary(hb, 2779.6, solve(hb, 2779.6))
        self.assertAlmostEqual(hz, 2779.591818, places=4)
        self.assertAlmostEqual(amplitude(q) / 2, 6.783709, places=5)
        self.assertLess(check["field_N"], 1e-8)
        self.assertLess(check["balance_uJ"], 1e-7)
        self.assertLess(check["curvature"], 0)
        for sign in (-1, 1):
            _, near, _ = Reference(hb.model, hz + sign * 0.02).response(hb, q)
            self.assertLess(amplitude(near), amplitude(q))
        sensitivities = peak_derivative(full, hz, q, "n0")
        results = []
        for p in (2.276375, 2.276575):
            _, f, y, _ = stationary(hb.with_parameters(n0=p), hz, q)
            results.append([f, amplitude(y) / 2])
        np.testing.assert_allclose(
            np.diff(results, axis=0)[0] / 0.0002, sensitivities, atol=3e-5, rtol=1e-5
        )

    def test_separation_correction_and_invalid_reuse(self):
        hb = problem(0.05)
        f = 2779.591818
        ref = Reference(hb.model, f)
        seed = solve(hb, f)
        full, q, check = ref.response(hb, seed)
        self.assertIsNot(full.fn, hb.fn)
        self.assertTrue(0.35 < contact(full, q)["open"] < 0.37)
        self.assertGreater(check["input_uJ"], check["viscous_uJ"])
        errors = []
        for correction in (False, True):
            u = solve(problem(0.05, count=4, corrected=correction), f, seed)
            errors.append(np.max(abs(phasor(u) - phasor(q))))
        self.assertLess(errors[1], 0.05 * errors[0])
        with self.assertRaises(ValueError):
            ref.transfer(tau * f + 1)
        with self.assertRaises(ValueError):
            ref.response(problem(0.05, drive=2), seed)
        with self.assertRaises(ArithmeticError):
            ref.balance(phasor(q), np.zeros((4, 2)), 0)
