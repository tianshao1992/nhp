"""Time-domain checks of contact, truncation and Floquet multipliers."""

import unittest
from importlib import import_module
from math import tau

import numpy as np
from scipy.linalg import expm

normal = import_module("papers.2003_friction_interface.normal_shooting")


class NormalShootingTests(unittest.TestCase):
    def test_open_linear_orbit_and_exact_variations(self):
        shot = normal.Shooting()
        shot.delta = np.full(2, -10.0)
        r, J, c = shot.linearize(shot.seed)
        np.testing.assert_allclose(r, 0, atol=1e-10)
        np.testing.assert_allclose(J + np.eye(len(c)), expm(tau * shot.A), atol=1e-10)
        np.testing.assert_array_equal(c, 0)

    def test_contact_variations_and_liouville_identity(self):
        shot = normal.Shooting()
        z = next(shot.trace()).state
        _, J, c = shot.linearize(z)
        eps = 1e-5
        fd = np.column_stack(
            [
                (shot.linearize(z + h)[0] - shot.linearize(z - h)[0]) / (2 * eps)
                for h in eps * np.eye(len(z))
            ]
        )
        np.testing.assert_allclose(np.column_stack((J, c)), fd, atol=1e-8, rtol=0)
        self.assertAlmostEqual(
            np.linalg.det(J + np.eye(len(c))), np.exp(tau * np.trace(shot.A)), delta=1e-9
        )

    def test_simultaneous_contacts_are_rejected(self):
        shot = normal.Shooting()
        shot.B[1] = shot.B[0]
        shot.delta[1] = shot.delta[0]
        with self.assertRaisesRegex(ArithmeticError, "simultaneous"):
            shot.integrate(shot.seed)

    def test_two_folds_three_flips_and_wrong_h3_root_count(self):
        _, rows = normal.study((3,), step=0.14)
        time = [r for r in rows if r["method"] == "shooting"]
        hb = [r for r in rows if r["method"] == "H3"]
        folds = [r for r in time if r["event"] == "fold"]
        flips = [r for r in time if r["event"] == "flip"]
        np.testing.assert_allclose(
            [r["kn"] for r in folds], [63.96492266, 35.23138684], atol=1e-6, rtol=0
        )
        np.testing.assert_allclose(
            [r["kn"] for r in flips], [8.47209177, 30.41202711, 51.37399528], atol=1e-6, rtol=0
        )
        self.assertLess(max(r["to_plus_one"] for r in folds), 1e-7)
        self.assertLess(max(r["to_minus_one"] for r in flips), 1e-7)
        self.assertLess(max(r["replay_um"] for r in time), 1e-7)
        self.assertLess(max(r["field_bound_N"] for r in hb), 1e-7)
        self.assertEqual(
            [r["event"] for r in hb], ["k=50", "k=192", "fold", "k=192", "fold", "k=192"]
        )
        roots = [r for r in time if r["event"] == "k=50"]
        np.testing.assert_allclose(
            [r["normal_um"] for r in roots], [0.07912579, 0.26017245, 0.22060374], atol=1e-7
        )
        self.assertEqual([r["radius"] > 1 for r in roots], [False, True, False])
        self.assertEqual([r["radius"] > 1 for r in time if r["event"] == "k=192"], [True])
