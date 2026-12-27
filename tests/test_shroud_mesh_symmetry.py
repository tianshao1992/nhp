"""Independent checks of transverse mesh crossings and finite Hill strip safeguards."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import tau

import numpy as np

from papers.disk import ALPHA, BETA
from papers.geometry import MESH

mesh = import_module("papers.2018_instability_boundary.mesh_symmetry")
winding = import_module("papers.2018_instability_boundary.winding")


def half_frequency(scale):
    """A Hermitian test pencil tuned to an exact root at z = i/2.

    Opposite temporal harmonics couple conjugate spatial orders. This fixture
    is a matrix-level test with ||J||₂ < k_n, not a simulated contact orbit.
    """
    omega = tau * 3140
    lam = 0.2 * omega**2
    diagonal = 0.11
    strength = (omega**2 / 4 - lam) / diagonal
    threshold = (ALPHA + BETA * lam) * omega / (2 * strength)
    residues = np.zeros((5, 1))
    residues[2] = strength / 1e6
    strip = winding.Strip(np.full((5, 1), lam), residues, 3140, 1)
    J = np.zeros((12, 12))
    for i, j in ((1, 7), (11, 5)):
        J[i, i] = J[j, j] = diagonal
        J[i, j] = J[j, i] = threshold * scale
    return strip, J


class StripBoundaries(unittest.TestCase):
    def test_contact_with_the_top_or_bottom_of_the_strip_rejects_the_count(self):
        strip, J = half_frequency(0.99)
        row = strip.trace(J)
        self.assertEqual((row["even"], row["odd"]), (0, 0))
        # The real part becomes positive at scale > 1, but the root is still on
        # the horizontal contour. A silent "zero" count would be misleading.
        for scale in (1.0, 1.01):
            strip, J = half_frequency(scale)
            with self.assertRaisesRegex(ArithmeticError, "singular contour"):
                strip.trace(J)

    def test_pole_radius_and_transfer_variation_bound(self):
        strip, J = half_frequency(0.99)
        for z in (0j, 0.449j, 0.5j, strip.right):
            G, radius, gamma = strip.transfer(z, True)
            for angle in tau * np.arange(8) / 8:
                g = strip.transfer(z + radius * np.exp(1j * angle), False)[0]
                self.assertTrue(np.all(abs(g - G) <= gamma * radius + 1e-14))
        for limit in (0, 1):
            with self.assertRaises(ValueError):
                strip.trace(J, limit=limit)
        with self.assertRaises(ValueError):
            winding.Strip(-strip.lam, strip.residue, 3140, 1)
        with self.assertRaises(ValueError):
            winding.Strip(strip.lam, -strip.residue, 3140, 1)


class MeshChecks(unittest.TestCase):
    def test_modal_predictor_is_not_the_direct_root(self):
        def matrix(x, direct):
            return np.diag([x - (0.3 if direct else 0.4), 2])

        root = mesh.crossing(matrix, (0.0, 1.0))
        self.assertAlmostEqual(root["estimate"], 0.4)
        self.assertAlmostEqual(root["value"], 0.3)
        self.assertGreaterEqual(root["direct"], 2)

        def outside(x, direct):
            return np.diag([x - (1.1 if direct else 0.4), 2])

        with self.assertRaisesRegex(ArithmeticError, "bracket"):
            mesh.crossing(outside, (0.0, 1.0))

        def multiple(x, direct):
            return np.diag([x - 0.5, x - 0.5 if direct else 1.0])

        with self.assertRaisesRegex(ArithmeticError, "non-simple"):
            mesh.crossing(multiple, (0.0, 1.0))

    @unittest.skipUnless(
        MESH.is_file() and find_spec("skfem"), "needs cached H8 mesh and scikit-fem"
    )
    def test_original_sparse_boundaries_match_the_eight_order_solution(self):
        model = mesh.Mesh(1)
        rows = {row["kind"]: row for row in mesh.study(model, 3)}
        self.assertAlmostEqual(rows["lower_N"]["value"], 0.122491004, delta=1e-8)
        self.assertAlmostEqual(rows["upper_N"]["value"], 0.192127777, delta=1e-8)
        self.assertAlmostEqual(rows["growth"]["multiplier"], 1.05191421, delta=1e-7)
        self.assertLess(model.residual, 1e-8)

    @unittest.skipUnless(
        MESH.is_file() and find_spec("skfem"), "needs cached H8 mesh and scikit-fem"
    )
    def test_transpose_slope_and_both_single_split_turns(self):
        model = mesh.Mesh(1)
        w, dw = tau * 3140, tau * 0.05
        for direct in (False, True):
            for k in (2, 4):
                _, slope = model.gain(k, w, direct, derivative=True)
                right = model.gain(k, w + dw, direct)
                left = model.gain(k, w - dw, direct)
                np.testing.assert_allclose(slope, (right - left) / (2 * dw), rtol=2e-6, atol=1e-9)
        turns = [mesh.direct_turn(model, 7, z, t) for z, t in mesh.predicted_turns(model, 7)]
        np.testing.assert_allclose(
            [r["Hz"] for r in turns], [3129.141072, 3129.626954], rtol=0, atol=1e-5
        )
        self.assertGreater(turns[0]["curvature"], 1.0)
        self.assertLess(turns[1]["curvature"], -4.0)
        self.assertLess(max(r["residual_um"] for r in turns), 1e-9)
