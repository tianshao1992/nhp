"""Four coordinates per sector, with an independently assembled quadratic pencil."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import pi, tau
from unittest.mock import patch

import numpy as np
from scipy.sparse import diags

from papers.disk import ALPHA, BETA, Modes
from papers.geometry import MESH

p = import_module("papers.2018_instability_boundary.projected_winding")


def fixture(phase=False):
    frequencies = np.array([2986.6, 6500.0, 11000.0, 91000.0])
    jump = np.array([15.649, 22.0, 13.0, 0.2])
    if phase:
        jump = jump * np.exp(1j * np.arange(4))
    K = diags((tau * frequencies) ** 2, dtype=jump.dtype, format="csc")
    M = diags(np.ones(4), dtype=jump.dtype, format="csc")
    load = np.vstack([np.zeros_like(jump), jump, np.zeros_like(jump)])
    return Modes(M, K, load, K.diagonal().real, load, None)


def schedule(amplitude):
    """Prescribed normal tangent schedule. Adjacent sectors differ by half a period."""
    x = np.zeros((4, 8), complex)
    x[1] = amplitude * (-1.0) ** np.arange(8)
    return p.tangent_blocks(x, 0.16)


def explicit_count(amplitude):
    """One joint with a rectangular contact window and four physical coordinates."""
    sector = fixture()
    w = tau * 3140
    h = np.arange(-3, 4)
    span = np.arccos(-0.16 / (p.KN * amplitude)) / pi
    derivative = p.KN * span * np.sinc((h[:, None] - h) * span)
    jump = sector.ports[1]
    A = 1e6 / w**2 * np.kron(derivative, np.outer(jump, jump))
    h = np.repeat(h, 4)
    lam = np.tile(sector.values, 7)
    damping = (ALPHA + BETA * lam) / w
    A = A + np.diag(lam / w**2 - h**2 + 1j * h * damping)
    B = np.diag(damping + 2j * h)
    eye = np.eye(len(h))
    pencil = np.block([[0 * eye, eye], [-A, -B]])
    roots = np.linalg.eigvals(pencil)
    return np.count_nonzero((abs(roots.imag) < 0.5) & (roots.real > 1e-9))


class ProjectionTests(unittest.TestCase):
    def test_bad_error_data_cannot_report_a_zero_count(self):
        sector = fixture()
        data = p.projection(sector, 3)
        for j, value in ((2, -data[2]), (3, [0, np.nan]), (4, -1), (5, 1)):
            corrupted = list(data)
            corrupted[j] = value
            with self.assertRaisesRegex(ValueError, "error data"):
                p.ProjectedStrip([corrupted] * 5, 3140, 3)
        model = p.ProjectedStrip([data] * 5, 3140, 3)
        g, r, bound = model.transfer(0, True)
        for bad in (np.full_like(bound, np.nan), -bound):
            with (
                patch.object(model, "transfer", return_value=(g, r, bad)),
                self.assertRaisesRegex(ArithmeticError, "contour variation"),
            ):
                model.trace(np.zeros_like(schedule(2)))
        sector.values[-1] = -1
        with self.assertRaisesRegex(ValueError, "open spectrum"):
            p.projection(sector, 3)

    def test_finite_count_matches_unreduced_pencil_and_insufficient_basis_is_rejected(self):
        sector = fixture()
        two = p.ProjectedStrip([p.projection(sector, 2)] * 5, 3140, 3)
        three = p.ProjectedStrip([p.projection(sector, 3)] * 5, 3140, 3)
        for amplitude, expected in ((1.3, 1), (2.0, 0)):
            self.assertEqual(explicit_count(amplitude), expected)
            J = schedule(amplitude)
            with self.assertRaises(p.InsufficientBasis):
                two.trace(J)
            self.assertGreater(two.worst, 20.0)
            result = three.trace(J)
            self.assertEqual((result["even"], result["odd"]), (4 * expected, 4 * expected))
            self.assertLess(three.worst, 0.5)
            self.assertLess(three.combined, 0.951)
            self.assertLess(result["max_phase"], pi / 2)

    def test_complex_load_and_an_entire_transfer_step(self):
        sector = fixture(phase=True)
        reduced = p.ProjectedStrip([p.projection(sector, 3)] * 5, 3140, 3)
        reference = p.Strip(
            np.tile(sector.values, (5, 1)), np.tile(abs(sector.ports[1]) ** 2, (5, 1)), 3140, 3
        )
        for z in (0j, 0.049j, 0.5j, 0.2 + 0.3j):
            _, radius, _ = reduced.transfer(z, True)
            bound = reduced.allowance(z, radius)
            for angle in tau * np.arange(8) / 8:
                shifted = z + radius * np.exp(1j * angle)
                if shifted.real < 0:
                    continue
                exact = reference.transfer(shifted, False)[0]
                trial = reduced.transfer(shifted, False)[0]
                self.assertTrue(np.all(abs(exact - trial) <= bound))
        direct = reference.transfer(0, False)[0][:, -16:]
        reduced.check(direct)
        with self.assertRaisesRegex(ArithmeticError, "discrepancy"):
            reduced.check(direct + 1.0)

    def test_rank_breakdown_and_contact_assumption(self):
        sector = fixture()
        model = p.ProjectedStrip([p.projection(sector, 3)] * 5, 3140, 3)
        J = schedule(1.3)
        with self.assertRaisesRegex(ValueError, "stiffness"):
            model.trace(2 * J)
        J[0, 1] += 1j
        with self.assertRaisesRegex(ValueError, "Hermitian"):
            model.trace(J)
        artificial = np.eye(len(J)) * p.KN / 2
        artificial[0, 0] = 0
        with self.assertRaisesRegex(ValueError, "conjugate symmetry"):
            model.trace(artificial)
        sector.ports[1, 1:] = 0.0
        with self.assertRaisesRegex(p.InsufficientBasis, "breakdown"):
            p.projection(sector, 2)

    @unittest.skipUnless(
        MESH.is_file() and find_spec("skfem"), "needs cached H8 mesh and scikit-fem"
    )
    def test_shifted_complex_frequencies_against_direct_sparse_fe(self):
        sector = p.modes(2)
        # Only the k=2 diagonal response is used, in slot 1 of the even block.
        model = p.ProjectedStrip([p.projection(sector, 24)] * 5, 3140, 31)
        jump = sector.ports[1]
        for z in (0.048j, 0.5j, 0.006 + 0.01j):
            g = model.transfer(z, False)[0]
            allowance = model.allowance(z, 0)
            for h in (-1, 1, 7, 31):
                Z = sector.dynamic(model.w * (h - 1j * z))
                with p.factor(Z) as solve:
                    u = solve(jump.conj())
                self.assertLess(np.linalg.norm(Z @ u - jump.conj()), 1e-7)
                slot = (h + model.order) * 4 + 1
                error = abs(g[0, slot] - 1e6 * (jump @ u))
                self.assertLess(error, 1e-6)
                self.assertLessEqual(error, allowance[0, slot])
