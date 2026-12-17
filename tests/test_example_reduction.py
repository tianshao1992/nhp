"""Reference-FRF identities and independent full-order equilibrium checks."""

import unittest
from importlib import import_module

import numpy as np

frf = import_module("examples.2010_reduced_frf.run")


class ReferenceFRF(unittest.TestCase):
    def setUp(self):
        self.model, self.ports = frf.chain()

    def test_reference_interpolation(self):
        freq = np.array([0.0, 3.0])
        exact = frf.transfer(self.model, self.ports, freq)
        approx = dict(frf.approximations(self.model, self.ports, 3, freq))
        for i, method in enumerate(("ref_0Hz", "ref_3Hz")):
            np.testing.assert_allclose(approx[method][i], exact[i], atol=1.0e-14)

    def test_full_modes_and_reaction(self):
        freq = np.array([0.0, 1.5, 2.04, 3.2, 7.95])
        modal = dict(frf.approximations(self.model, self.ports, 16, freq))["modal"]
        for k in (0.0, 1.0e4, 1.0e10):
            exact = frf.direct(self.model, self.ports, freq, k)
            np.testing.assert_allclose(frf.attach(modal, k), exact, rtol=1.0e-8, atol=1.0e-12)

    def test_five_mode_correction(self):
        freq = np.linspace(0.0, 8.0, 401)
        full, _ = frf.direct(self.model, self.ports, freq, 1.0e10)
        errors = {}
        for method, h in frf.approximations(self.model, self.ports, 5, freq):
            x, _ = frf.attach(h, 1.0e10)
            errors[method] = np.linalg.norm(x - full)
        for method in ("ref_0Hz", "ref_3Hz"):
            self.assertLess(errors[method], errors["modal"] / 2)
