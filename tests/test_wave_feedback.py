"""Physical ring with a nonsymmetric complex aerodynamic influence matrix."""

import unittest

import numpy as np

from nhp.fem.mistuning import sweep
from research.mistuning.aero import Feedback
from research.mistuning.full import balance, static_inverse
from research.mistuning.reduction import reduce
from tests.test_wave_mistuning import model


def reference(s, delta, eo, hz, loss, a):
    """Build the ND influence by explicit positive-angle sums, including shared nodes."""
    n = len(delta)
    angle = 2 * np.pi * np.arange(n) / n
    mat = np.zeros((2 * n, 2 * n), complex)
    load = np.zeros(2 * n, complex)
    w = np.zeros((n, 2 * n))
    for j, d in enumerate(delta):
        ids = (2 * j + np.arange(3)) % (2 * n)
        local = (1 + 1j * loss) * (s.k + d * s.blade) - (2 * np.pi * hz) ** 2 * s.m
        mat[np.ix_(ids, ids)] += local.toarray()
        load[ids] += s.force * np.exp(-1j * eo * angle[j])
        w[j, ids] = a.coordinate
    v = np.exp(1j * np.outer(angle, np.arange(n)))
    influence = (v * a.coefficients) @ v.conj().T / n
    mat += w.T @ influence @ w
    return np.linalg.solve(mat, load)[1::2]


class FeedbackTests(unittest.TestCase):
    def test_signed_phase_and_physical_feedback(self):
        w = np.array([1.0, 2.0, -1.0])
        coef = np.array([1.0, -2.0, 4.0, 3.0, 5.0]) + 0.5j
        a = Feedback(coef, w)
        for j in range(5):
            u = np.exp(2j * np.pi * j * np.arange(5) / 5) * w[:, None]
            np.testing.assert_allclose(a.apply(u), coef[j] * (w @ w) * u, atol=1e-12)
        with self.assertRaises(ValueError):
            a.apply(u[:, :4])
        with self.assertRaises(ValueError):
            Feedback(coef, 1j * w)

    def test_projection_and_residual_on_explicit_ring(self):
        part = model()
        for n in (5, 6):
            delta = np.linspace(-0.18, 0.12, n)
            basis, v = reduce(part, n, steps=1, enrich=0)
            a = Feedback(
                np.linspace(-0.13, 0.5, n) + 1j * np.linspace(0.1, 0.3, n),
                np.array([1.0, -0.3, 0.24]),
            )
            matrix = a.project(part, v)
            with static_inverse(part, n) as solve:
                for eo in (-2, 2):
                    loss = 0.015
                    hz = 0.25
                    ref = reference(part, delta, eo, hz, loss, a)
                    for direct in (True, False):
                        got = sweep(
                            *basis.system(delta, eo), [hz], loss, feedback=matrix, direct=direct
                        )
                        np.testing.assert_allclose(got[0], ref, atol=1e-12, rtol=1e-12)
                    check = balance(
                        part,
                        basis,
                        v,
                        solve,
                        delta,
                        eo,
                        hz,
                        loss,
                        modes=1,
                        feedback=a,
                        tol=1e-10,
                        limit=60,
                    )
                    self.assertTrue(check.converged)
                    np.testing.assert_allclose(check.tips, ref, atol=1e-10, rtol=1e-10)
                    wrong = reference(
                        part,
                        delta,
                        eo,
                        hz,
                        loss,
                        Feedback(a.coefficients[-np.arange(n)], a.coordinate),
                    )
                    self.assertGreater(np.linalg.norm(wrong - ref), 1e-3)

    def test_defective_pencil_and_singular_frequency(self):
        k = np.eye(2)
        f = np.ones(2)
        jordan = np.array([[0.0, 1.0], [0.0, 0.0]])
        with self.assertWarnsRegex(RuntimeWarning, "Ill-conditioned"):
            y = sweep(k, f, k, [0, 0.1], 0.02, feedback=jordan)
        ref = sweep(k, f, k, [0, 0.1], 0.02, feedback=jordan, direct=True)
        np.testing.assert_allclose(y, ref)
        with self.assertRaises(np.linalg.LinAlgError):
            sweep(k, f, k, [0], 0.02, feedback=-(1 + 0.02j) * k)
        for invalid in (np.ones(2), np.full((2, 2), np.nan)):
            with self.assertRaises(ValueError):
                sweep(k, f, k, [0], 0.02, feedback=invalid)
