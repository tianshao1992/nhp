"""Assemble real coupled sectors independently of the scalar flexibility update."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from scipy import sparse

from nhp.fem.cyclic import blocks, ring
from research.mistuning import impeller_mass as study
from research.mistuning.reduction import Sector
from tests.test_wave_mistuning import model


class InertiaTests(unittest.TestCase):
    def test_wrong_readout_near_a_coupled_pole_is_rejected(self):
        eye = sparse.eye(2, format="csr")
        part = Sector(eye, eye, eye, eye, 0 * eye, np.array([1.0, 1000.0]), 0)
        f = np.sqrt(0.5) / (2 * np.pi)
        y = np.full((1, 2), -50j)
        with redirect_stdout(StringIO()):
            study.verify(part, f, np.ones_like(y.real), y, "scipy")
            with self.assertRaisesRegex(ArithmeticError, "Physical check"):
                study.verify(part, f, np.ones_like(y.real), y * (1 + 1e-5), "scipy")

    def test_full_ring_with_asymmetric_inertia(self):
        part = model()
        # The probe also crosses the cyclic boundary in this test.
        part.tip = 2
        for n in (5, 6):
            mass = np.linspace(0, 0.3, n) ** 2
            k, m = [ring(*blocks(a, part.t0, part.t1), n).toarray() for a in (part.k, part.m)]
            force = part.assemble(np.tile(part.force[:, None], n)).T.ravel()
            probe = np.zeros((n, len(k)))
            for j in range(n):
                v = np.zeros((3, n))
                v[part.tip, j] = 1
                probe[j] = part.assemble(v).T.ravel()
            m += probe.T @ (mass[:, None] * probe)
            hz = np.linspace(0.15, 0.6, 21)
            ref = np.stack(
                [
                    probe
                    @ np.linalg.solve((1 + 1j * study.LOSS) * k - (2 * np.pi * f) ** 2 * m, force)
                    for f in hz
                ]
            )
            for compress in (False, True):
                with redirect_stdout(StringIO()):
                    b, h, count = study.transfers(part, n, hz, "scipy", compress=compress, tol=1e-9)
                    y = study.response_at_ports(hz, b, h, mass)
                    np.testing.assert_allclose(y, ref, rtol=1e-8, atol=1e-10)
                    if compress:
                        self.assertLess(count, len(hz))
                    study.verify(part, hz[6], mass[None], y[None, 6], "scipy", tol=1e-9)
                    with self.assertRaises(ArithmeticError):
                        study.verify(part, hz[6], mass[None], 1.01 * y[None, 6], "scipy")
                moved = study.response_at_ports(hz, b, h, np.roll(mass, 1))
                np.testing.assert_allclose(moved, np.roll(y, 1, axis=1), rtol=1e-10)
                self.assertGreater(abs(h.imag).max(), 1e-4)

    def test_reject_nonreciprocal_stiffness_and_negative_mass(self):
        part = model()
        part.k[0, 1] += 0.2
        with self.assertRaises(ValueError):
            study.transfers(part, 5, [0.5], "scipy")
        with self.assertRaises(ValueError):
            study.response_at_ports([1], [1], [[1, 1]], [-1, 0])
        with self.assertRaises(ValueError):
            study.response_at_ports([1], [np.nan], [[1, 1]], [1, 0])
