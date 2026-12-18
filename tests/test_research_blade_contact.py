"""Offline checks for the TurboTopo research calculation. No downloaded inputs."""

import unittest

import numpy as np

from nhp.fem import FEMatrices
from research.blade_contact.dlft import DLFT, interface_map


class BladeContactTests(unittest.TestCase):
    def setUp(self):
        self.b = np.c_[np.eye(3), -np.eye(3)]
        self.fe = FEMatrices(M=np.eye(6), C=0.2 * np.eye(6), K=np.diag(np.arange(4, 10)))
        self.case = {
            "system": {"nti": 64},
            "connectors": {
                "Forcing": {"type": "CosinusForcing", "amp": 0.1},
                "pair": {"type": "DLFT3D", "mu": 0.5, "N0": 10.0, "eps": 20.0, "g": 0.0},
            },
        }

    def test_reaction_sign_and_relative_motion(self):
        z = self.fe.K.toarray() - np.eye(6) + 0.2j * np.eye(6)
        load = np.arange(6.0)
        relative = np.array([0.1, 0.2j, -0.3])
        u, force = interface_map(z, load, self.b)
        q = np.r_[1, relative]
        np.testing.assert_allclose(self.b @ (u @ q), relative, atol=1e-13)
        np.testing.assert_allclose(z @ (u @ q) + self.b.T @ (force @ q), load, atol=1e-13)

    def test_stick_limit_with_and_without_dc(self):
        for dc in (True, False):
            model = DLFT(self.fe, self.b, 1, self.case, dc=dc)
            _, amp, tied, residual, opened = model.solve(1.0)
            # Two unit masses translate together in the first tangential direction.
            expected = 0.1 / abs(5 + 8 - 2 + 0.4j)
            self.assertAlmostEqual(amp, expected)
            self.assertAlmostEqual(tied, expected)
            self.assertLess(residual, 1e-12)
            self.assertEqual(opened, 0)

    def test_two_tangents_share_one_friction_limit(self):
        model = DLFT(self.fe, self.b, 1, self.case)
        trial = np.zeros((3, 3))
        trial[1:, 0] = [6, 8]
        force = trial - model.correction(trial)
        np.testing.assert_allclose(force[:, 0], [0, 3, 4], atol=1e-13)
