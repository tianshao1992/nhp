"""Independent fixture for the eight-contact HBM and a real Hill multiplier."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import tau
from unittest.mock import patch

import numpy as np
from scipy.sparse import csc_matrix

from papers.disk import ALPHA, BETA, Modes
from papers.geometry import MESH
from papers.orbits import BN, FN, PN

full = import_module("papers.2018_instability_boundary.full_symmetry")
bloch = import_module("papers.2018_instability_boundary.bloch")
arcs = import_module("papers.2018_instability_boundary.symmetry_arcs")
winding = import_module("papers.2018_instability_boundary.winding")


def oscillator(k):
    """One physical coordinate, mass 1. No stored eigenpairs or static flexibility."""
    k = min(k, 8 - k)
    hz = (2982.91, 2984.06, 2986.60, 2988.85, FN)[k]
    jump = (0.0, 8.468, 15.649, 20.448, BN)[k]
    ext = PN * BN if k == 4 else 0.0
    return Modes(
        csc_matrix([[1.0]]),
        csc_matrix([[(tau * hz) ** 2]]),
        np.array([[0], [jump], [ext]]),
        None,
        None,
        None,
    )


def families():
    data = []
    for k in range(5):
        mode = oscillator(k)
        data.append(bloch.Family(np.array([mode.stiffness[0, 0]]), *mode.ports[1:]))
    return data


def companion_counts(J, order):
    """Explicit quadratic Hill pencil, with one oscillator per spatial order."""
    h = np.repeat(np.arange(-order, order + 1), 4)
    k = np.tile(np.arange(0, 8, 2), 2 * order + 1)
    w = tau * 3140
    identity = np.eye(len(h))
    counts = []
    for parity in (0, 1):
        modes = [oscillator(index) for index in k + parity]
        freq2 = np.array([m.stiffness[0, 0] for m in modes])
        jump = np.array([m.ports[1, 0] for m in modes])
        damping = (ALPHA + BETA * freq2) / w
        A = np.diag(freq2 / w**2 - h**2 + 1j * h * damping)
        A += 1e6 / w**2 * np.outer(jump, jump) * J
        B = np.diag(damping + 2j * h)
        roots = np.linalg.eigvals(np.block([[0 * identity, identity], [-A, -B]]))
        counts.append(np.count_nonzero((roots.real > 1e-9) & (abs(roots.imag) < 0.5)))
    return tuple(counts)


class FullSymmetryTests(unittest.TestCase):
    def test_contour_bound_requires_a_physical_tangent(self):
        strip = winding.Strip(np.ones((5, 1)), np.ones((5, 1)), 3140, 1)
        for block in (np.eye(11), np.eye(12) * 1j, np.eye(12) * 2 * winding.KN, -np.eye(12)):
            with self.assertRaises(ValueError):
                strip.trace(block)
        for residues in (np.zeros((5, 1)), np.ones((4, 1)), np.full((5, 1), np.inf)):
            with self.assertRaises(ValueError):
                winding.Strip(np.ones((5, 1)), residues, 3140, 1)

    @patch.object(full, "modes", side_effect=oscillator)
    def test_strip_counts_match_explicit_companion_and_time_domain(self, _):
        model = full.FullRing(3140, 7)
        strip = winding.Strip(*winding.spectral_data(model), 3140, 7)
        self.assertLess(strip.check(model), 1e-12)
        ring, targets, rows = full.study(families())
        time_counts = {r["pattern"]: r["unstable_count"] for r in rows}
        for name, target in targets.items():
            seed = full.project(ring, *target, 7, 0.16)
            x, _ = full.balance(model.G, model.free, 0.16, seed)
            J = winding.tangent_blocks(x, 0.16)
            self.assertLess(np.max(abs(J - J.conj().T)), 1e-12)
            row = strip.trace(J)
            counts = row["even"], row["odd"]
            self.assertEqual(counts, companion_counts(J, 7))
            self.assertEqual(sum(counts), time_counts.get(name, 2))
            self.assertLess(row["max_phase"], np.pi / 2)
            self.assertLess(min(strip.coarse(J)[0]), 0)
        x[0, 5] += 0.1
        with self.assertRaisesRegex(ValueError, "repetition"):
            winding.tangent_blocks(x, 0.16)

    @patch.object(full, "modes", side_effect=oscillator)
    def test_strip_refuses_to_count_on_the_transverse_boundary(self, _):
        model = full.FullRing(3140, 3)
        strip = winding.Strip(*winding.spectral_data(model), 3140, 3)
        p = next(full.pressure_edges(model, model.free))["p_N"]
        _, x, _ = full.alternating(model, p, model.free)
        J = winding.tangent_blocks(x, p)
        with self.assertRaises(ArithmeticError):
            strip.step(0, J, 0.9)

    def test_real_dc_and_preload_are_not_doubled_or_omitted(self):
        x = np.zeros((2, 8), complex)
        x[0, 0] = 2
        x[1, 0] = -3j
        self.assertAlmostEqual(full.differences(x)["even_um"], 5)
        G = np.stack([np.eye(8), np.eye(8)]).astype(complex)
        free = np.zeros_like(x)
        free[0, 0] = -3
        q, r = full.balance(G, free, 0.16, free)
        self.assertAlmostEqual(q[0, 0], -2.84)
        self.assertAlmostEqual(r[0, 0], -0.16)
        np.testing.assert_allclose(q[:, 1:], 0, atol=1e-12)
        np.testing.assert_allclose(r[:, 1:], 0, atol=1e-12)

    def test_grazing_at_one_joint_rejected_even_when_the_others_switch(self):
        x = np.zeros((2, 8), complex)
        x[1] = 2.0
        x[1, 0] = full.P / full.KN
        with self.assertRaisesRegex(ArithmeticError, "tangential"):
            arcs.contact_state(x)
        x[1, 0] -= 0.01
        self.assertEqual(arcs.contact_state(x)["closed_joints"], 1)

    @patch.object(full, "modes", side_effect=oscillator)
    def test_hill_root_matches_exact_time_domain_multiplier(self, _):
        fam = families()
        o = bloch.Pair(fam, 3140, 0).at_preload(0.16, 0.6, 2.6)
        target = bloch.Pair(fam, 3140, 2).rho(o.d)
        ring = full.FullRing(3140, 15)
        q, r = full.balance(ring.G, ring.free, 0.16, ring.free)
        self.assertLess(ring.recover(q, r)["defect_uJ"], 1e-10)
        certificate = full.growth(ring, q, 0.16, 0)
        self.assertAlmostEqual(certificate["multiplier"], target, delta=2e-7)
        self.assertLess(certificate["mode_residual_N"], 1e-10)
        self.assertLess(certificate["mode_jump_um"], 1e-9)
        q[1, 2] += 0.1
        with self.assertRaisesRegex(ValueError, "synchronized"):
            full.growth(ring, q, 0.16, 0)
        with self.assertRaisesRegex(ArithmeticError, "FE balance"):
            ring.recover(q, r)
        with self.assertRaisesRegex(ArithmeticError, "no bracket"):
            full.growth(ring, np.zeros_like(q), 0.16, 0)

    @patch.object(full, "modes", side_effect=oscillator)
    def test_receptance_slope_and_sine_zero_guard(self, _):
        df = 0.001
        a, center, b = [full.FullRing(3140 + step, 3) for step in (-df, 0, df)]
        dG, dg = arcs.derivative(center)
        np.testing.assert_allclose(dG, (b.G - a.G) / (2 * df), atol=1e-9, rtol=1e-7)
        np.testing.assert_allclose(dg, (b.free - a.free) / (2 * df), atol=1e-9, rtol=1e-7)
        q = arcs.pack(center.free)
        q[8] = 1e-13
        np.testing.assert_allclose(arcs.unpack(q), center.free)
        q[8] = 1e-4
        with self.assertRaisesRegex(ValueError, "sine"):
            arcs.unpack(q)

    @patch.object(full, "modes", side_effect=oscillator)
    def test_implicit_contrast_slope_and_vanishing_contrast(self, _):
        ring, targets, _ = full.study(families())
        model = full.FullRing(3140, 7)
        seed = full.project(ring, *targets["both"], 7, 0.16)
        x, _ = full.balance(model.G, model.free, 0.16, seed)
        value = arcs.contrast(model, x)
        df = 0.001
        amplitudes = []
        for f in (3140 - df, 3140 + df):
            side = full.FullRing(f, 7)
            q, _ = full.balance(side.G, side.free, 0.16, x)
            amplitudes.append(abs(q[1, 0] - q[1, 2]))
        slope = (amplitudes[1] - amplitudes[0]) / (2 * df)
        self.assertAlmostEqual(value["slope_um_Hz"], slope, delta=1e-7)
        q, _ = full.balance(model.G, model.free, 0.16, model.free)
        with self.assertRaisesRegex(ArithmeticError, "regular split solution"):
            arcs.contrast(model, q)

    @patch.object(full, "modes", side_effect=oscillator)
    def test_two_crossings_and_opposite_fold(self, _):
        (low, v), (high, w) = arcs.frequency_edges(7)
        self.assertAlmostEqual(low["Hz"], 3117.38325, delta=1e-4)
        self.assertAlmostEqual(high["Hz"], 3158.25182, delta=1e-4)
        for edge, direction in ((low, v), (high, w)):
            a, b, c, d = arcs.approach(edge, direction)
            self.assertEqual((a["status"], b["status"]), ("even", "both"))
            self.assertAlmostEqual(a["even_um"] / c["even_um"], 2, delta=0.01)
            self.assertAlmostEqual(b["even_um"] / d["even_um"], 2, delta=0.01)
        row, model, x = arcs.switch(low, v, 3129.41728)
        self.assertEqual(row["closed_joints"], 2)
        graze = arcs.graze(model, x)
        self.assertGreater(graze["singular"], 0.01)
        self.assertLess(graze["slope_um_Hz"], -0.60)
        turn, roots = arcs.fold(model, x, 1)
        self.assertAlmostEqual(turn["Hz"], 3129.88859, delta=1e-4)
        self.assertAlmostEqual(turn["Hz"] - graze["Hz"], 0.01095, delta=1e-4)
        self.assertLess(turn["curvature"], -4)
        self.assertEqual({r["closed_joints"] for r in roots}, {0, 2})

    @patch.object(full, "modes", side_effect=oscillator)
    def test_split_branch_turn_and_two_separate_full_corrections(self, _):
        ring, targets, _ = full.study(families())
        x = full.project(ring, *targets["even"], 7, 0.16)
        for f in (3140, 3135, 3130):
            model = full.FullRing(f, 7)
            x, _ = full.balance(model.G, model.free, 0.16, x)
        turn, roots = arcs.fold(model, x)
        self.assertAlmostEqual(turn["Hz"], 3129.39728, delta=2e-5)
        self.assertLess(turn["singular"], 1e-9)
        self.assertGreater(turn["second"], 0.1)
        self.assertGreater(turn["curvature"], 1.0)
        self.assertGreater(abs(roots[0]["even_um"] - roots[1]["even_um"]), 0.01)
        self.assertTrue(all(r["field_N"] < 1e-10 for r in roots))

    @unittest.skipUnless(
        MESH.is_file() and find_spec("skfem"), "needs cached H8 mesh and scikit-fem"
    )
    def test_h8_exact_fields_and_two_transverse_boundaries(self):
        ring = full.FullRing(3140, 3)
        q, r = full.balance(ring.G, ring.free, 0.16, ring.free)
        self.assertLess(ring.recover(q, r)["field_N"], 1e-8)
        np.testing.assert_allclose(ring.gains[:, 2], ring.gains[:, 6], atol=1e-15, rtol=1e-9)
        roots = list(full.pressure_edges(ring, q))
        np.testing.assert_allclose([row["p_N"] for row in roots], [0.122491, 0.192128], atol=1e-6)
        self.assertLess(max(abs(row["det"]) for row in roots), 1e-9)
