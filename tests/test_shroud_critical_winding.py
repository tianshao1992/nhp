"""无需网格的漏判对照 / Two physical coordinates at each independent contact."""

from importlib import import_module
from math import tau
from unittest import TestCase

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import diags

from papers.disk import ALPHA, BETA, Modes

c = import_module("papers.2018_instability_boundary.critical_winding")
full = import_module("papers.2018_instability_boundary.full_symmetry")


def model(n):
    lam = (tau * np.array([2986.6, 6500.0])) ** 2
    ports = np.array([[0.0, 0.0], [15.649, 22.0], [0.0, 0.0]])
    sector = Modes(
        diags([1.0, 1.0], format="csc"), diags(lam, format="csc"), ports, lam, ports, None
    )
    return c.ProjectedStrip([c.projection(sector, n)] * 5, 3140, 3)


def displacement(amplitude):
    x = np.zeros((4, 8), complex)
    x[1] = amplitude * (-1.0) ** np.arange(8)
    return x


def exact(sigma):
    # Independent scalar responses of the two physical coordinates.
    s = tau * 3140 * (sigma + 1j * np.arange(4))[:, None]
    lam = (tau * np.array([2986.6, 6500.0])) ** 2
    return 1e6 * np.sum(
        np.array([15.649, 22.0]) ** 2 / (lam + s * (ALPHA + BETA * lam + s)), axis=1
    )


class CriticalWindingTests(TestCase):
    def test_raw_zero_is_rejected_and_a_genuine_zero_is_retained(self):
        one, two = model(1), model(2)
        for amplitude, expected in ((1.3, 4), (2.0, 0)):
            x = displacement(amplitude)
            J = c.tangent_blocks(x, 0.16)
            raw = c.unchecked(one, J)
            self.assertEqual((raw["even"], raw["odd"]), (0, 0))
            self.assertLess(raw["max_phase"], 0.5)
            missing = c.checked(one, J)
            self.assertEqual(missing["status"], "unresolved")
            self.assertEqual((missing["even"], missing["odd"]), (None, None))
            result = c.checked(two, J)
            self.assertEqual(result["status"], "accepted")
            self.assertEqual((result["even"], result["odd"]), (expected, expected))
            if expected:
                tangent = full.tangent(x[:, 0], 0.16)
                self.assertLess(np.linalg.det(c.hill(exact(0), tangent)), 0)
                self.assertGreater(np.linalg.det(c.hill(exact(0.01), tangent)), 0)

    def test_near_zero_growth_requires_direct_bracketing(self):
        m = model(2)
        target = 2e-8

        def tangent(a):
            return full.tangent(displacement(a)[:, 0], 0.16)

        a = brentq(lambda a: np.linalg.det(c.hill(exact(target), tangent(a))), 1.3, 2)
        T = tangent(a)

        def predicted(z):
            return np.linalg.det(c.hill(c.transverse(m, z), T))

        def direct(z):
            return np.linalg.det(c.hill(exact(z), T))

        bracket = c.growth_bracket(predicted, direct)
        self.assertLess(bracket["lower_z"], target)
        self.assertGreater(bracket["upper_z"], target)
        for invalid in (lambda z: 1.0, lambda z: np.nan, lambda z: -direct(z)):
            with self.assertRaisesRegex(ArithmeticError, "not bracketed"):
                c.growth_bracket(predicted, invalid)

    def test_eo4_selection_preserves_the_direct_columns(self):
        direct = np.arange(40, dtype=float).reshape(2, -1).astype(complex)
        direct[0, 0] = 1e-15j
        orbit = c.alternating(direct, 3 + 2j, 3)
        np.testing.assert_array_equal(orbit.base, [0, 6, 8, 14])
        np.testing.assert_array_equal(orbit.transverse, [1, 5, 9, 13])
        np.testing.assert_array_equal(orbit.free, [0, 3 + 2j, 0, 0])
        self.assertEqual(direct[0, 0], 1e-15j)
