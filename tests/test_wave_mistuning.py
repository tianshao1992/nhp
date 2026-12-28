"""独立全环基线 / Explicit physical assembly without FFT or modal coupling."""

import unittest

import numpy as np
from scipy import sparse

from nhp.fem.mistuning import WaveBasis, blade_peak, sweep
from research.mistuning.full import balance, static_inverse
from research.mistuning.reduction import Sector, augment, reduce
from research.mistuning.rotor67 import pressure


def model():
    # Local DOFs [a_j,b_j,a_{j+1}]. Mass and blade stiffness both see the forward trace.
    b = np.array([[2.0, -0.4, 0.1], [-0.4, 1.0, 0.2], [0.1, 0.2, 0.3]])
    k = b + np.array([[5.0, -0.1, -2.0], [-0.1, 7.0, -0.2], [-2.0, -0.2, 3.0]])
    return Sector(
        sparse.csr_matrix(k),
        sparse.diags([1.0, 1.6, 0.3]),
        sparse.csr_matrix(b),
        sparse.csr_matrix([[1.0, 0], [0, 1], [0, 0]]),
        sparse.csr_matrix([[0.0, 0], [0, 0], [1.0, 0]]),
        np.array([1 + 2j, 1 - 0.2j, 0.25j]),
        1,
    )


def direct(s, delta, eo, hz, loss):
    n = len(delta)
    k = np.zeros((2 * n, 2 * n))
    m = np.zeros_like(k)
    f = np.zeros(2 * n, complex)
    for j, d in enumerate(delta):
        ids = np.arange(2 * j, 2 * j + 3) % (2 * n)
        k[np.ix_(ids, ids)] += (s.k + d * s.blade).toarray()
        m[np.ix_(ids, ids)] += s.m.toarray()
        f[ids] += s.force * np.exp(-2j * np.pi * eo * j / n)
    return np.stack(
        [np.linalg.solve((1 + 1j * loss) * k - (2 * np.pi * w) ** 2 * m, f)[1::2] for w in hz]
    )


class WaveTests(unittest.TestCase):
    def test_small_full_basis_and_repeated_peak_search(self):
        sector = model()
        delta = np.array([0.03, 0.05, -0.05, -0.03, 0.12])
        basis, _ = reduce(sector, len(delta), modes=2)
        with self.assertRaises(ValueError):
            reduce(sector, len(delta), modes=3)
        hz = np.linspace(0.33, 0.4, 51)
        expected = direct(sector, delta, -1, hz, 0.05)
        calc = sweep(*basis.system(delta, -1), hz, 0.05)
        np.testing.assert_allclose(calc, expected, atol=2e-12)
        matrix = np.eye(10) * (0.01 + 0.01j)
        matrix[0, 2] = 0.12j

        def peak(d):
            return blade_peak(basis, d, -1, 0.05, 2, (0.343, 0.364), feedback=matrix)

        ref = peak(delta)
        scale = 1e-5
        for j, unit in enumerate(np.eye(len(delta))):
            lo, hi = peak(delta - scale * unit), peak(delta + scale * unit)
            fd = (np.array([hi.hz, hi.amplitude]) - np.array([lo.hz, lo.amplitude])) / (2 * scale)
            np.testing.assert_allclose([ref.dhz[j], ref.damplitude[j]], fd, rtol=1e-6, atol=2e-9)
        # A locally flat or rising segment is not a peak.
        with self.assertRaisesRegex(ValueError, "slope"):
            blade_peak(basis, delta, -1, 0.05, 2, (0.1, 0.11), feedback=matrix)
        for blade, window in ((-1, (0.1, 0.5)), (5, (0.1, 0.5)), (0, (0.3, 0.2))):
            with self.assertRaises(ValueError):
                blade_peak(basis, delta, -1, 0.05, blade, window)

    def test_isolated_mode_dimensions_and_analytic_peak(self):
        lam = (2 * np.pi) ** 2
        b = WaveBasis(np.array([[lam]]), np.array([[lam]]), np.ones((1, 1)), np.ones((1, 1)))
        p = blade_peak(b, [0.21], 0, 0.02, 0, (1.0, 1.2))
        self.assertAlmostEqual(p.hz, 1.1)
        self.assertAlmostEqual(p.amplitude, 1 / (0.02 * lam * 1.21))
        self.assertAlmostEqual(p.dhz[0], 1 / 2.2)
        self.assertAlmostEqual(p.damplitude[0], -p.amplitude / 1.21)
        with self.assertRaises(ArithmeticError):
            blade_peak(b, [0.21], 0, 0.02, 0, 1.08)

    def test_mixed_derivative_with_nonhermitian_feedback(self):
        from research.mistuning.peak_gradient import autograd_peak

        b, _ = reduce(model(), 5, modes=2)
        delta = np.array([0.03, 0.05, -0.05, -0.03, 0.12])
        matrix = np.eye(10) * (0.01 + 0.01j)
        matrix[0, 2] = 0.12j
        ref = blade_peak(b, delta, -2, 0.01, 2, (0.35, 0.36), feedback=matrix)
        hz = ref.hz
        fixed = blade_peak(b, delta, -2, 0.01, 2, hz, feedback=matrix)
        df, da = autograd_peak(b, matrix, delta, 2, hz)
        np.testing.assert_allclose(df, fixed.dhz, atol=1e-11)
        np.testing.assert_allclose(da, fixed.damplitude, atol=1e-9)
        with self.assertRaises(ArithmeticError):
            autograd_peak(b, matrix, delta, 2, hz + 0.01)

    def test_repeated_complex_modes_preserve_mass(self):
        eye = sparse.eye(12, format="csr")
        k = sparse.diags([1.0, 1.0, 1.0, *range(2, 11)])
        load = np.arange(12) + 1j
        s = Sector(k, eye, 0.2 * eye, eye, 0 * eye, load, 0)
        b, v = reduce(s, 3, modes=3)
        for w in v:
            np.testing.assert_allclose(w.conj().T @ w, np.eye(3), atol=1e-12)
        u = sweep(*b.system(np.zeros(3), 1), [0], 0.01)
        expected = 1j * np.exp(-2j * np.pi * np.arange(3) / 3) / (1 + 0.01j)
        np.testing.assert_allclose(u[0], expected, atol=1e-12)

    def test_signed_orders_and_shared_nodes(self):
        s = model()
        hz = [0.0, 0.32, 0.4, 0.51]
        for n in (5, 6):
            b, v = reduce(s, n, steps=1, enrich=0)
            for eo in (-2, 0, 2, n // 2, n + 2):
                for d in (np.zeros(n), np.linspace(-0.32, 0.2, n)):
                    ref = direct(s, d, eo, hz, 0.015)
                    args = b.system(d, eo)
                    for flag in (False, True):
                        got = sweep(*args, hz, 0.015, direct=flag)
                        np.testing.assert_allclose(got, ref, rtol=2e-12, atol=1e-13)
                    self.assertEqual(v.shape, (n, 2, 2))

    def test_rotating_pattern_rotates_amplitude_not_phase(self):
        b, _ = reduce(model(), 7, steps=1, enrich=0)
        d = np.array([-0.1, 0.02, 0, 0.15, -0.01, 0.12, -0.3])

        def response(x):
            return sweep(*b.system(x, -2), [0.395], 0.02)

        y = response(d)
        shift = response(np.roll(d, 1))
        np.testing.assert_allclose(
            shift, np.roll(y, 1, axis=1) * np.exp(4j * np.pi / 7), atol=1e-12
        )
        self.assertGreater(np.linalg.norm(shift - y), 0.1)

    def test_full_residual_and_underresolved_initial_solution(self):
        s = model()
        for n in (5, 6):
            d = np.linspace(-0.1, 0.12, n)
            b, v = reduce(s, n, steps=1, enrich=0)
            with static_inverse(s, n) as inverse:
                with self.assertRaises(ValueError):
                    inverse(np.ones((2, n + 1)))
                args = s, b, v, inverse, d, 2, 0.25, 0.02
                initial = balance(*args, modes=1, limit=0)
                self.assertFalse(initial.converged)
                ref = direct(s, d, 2, [0.25], 0.02)[0]
                result = balance(*args, modes=1, tol=1e-10, limit=60)
                self.assertTrue(result.converged)
                np.testing.assert_allclose(result.tips, ref, atol=1e-10)
                self.assertGreater(np.linalg.norm(initial.tips - ref), 1e-2)

    def test_data_errors_and_mode_cutoff(self):
        b, _ = reduce(model(), 5, steps=1, enrich=0)
        self.assertEqual(b.system([0] * 5, 0, modes=1)[0].shape, (5, 5))
        for delta in ([-1] * 5, [1] * 4, [np.nan] * 5, [0j] * 5):
            with self.assertRaises(ValueError):
                b.system(delta, 2)
        for hz, loss in (([-1], 0.01), ([1], 0), ([1], np.inf), ([], 1)):
            with self.assertRaises(ValueError):
                sweep(*b.system([0] * 5, 0), hz, loss)
        with self.assertRaises(ValueError):
            sweep([[1, 2], [0, 1]], [1, 1], [[1, 0]], [1], 0.1)
        with self.assertRaises(ValueError):
            WaveBasis.project([[1]], np.ones((1, 2, 1)), np.eye(2), np.ones(2), 2)

    def test_dependent_ritz_loads(self):
        m = np.diag([1.0, 2.0, 3.0])
        v = augment(np.empty((3, 0)), np.array([[1.0, 2.0, 0], [1.0, 2.0, 0], [1.0, 2.0, 0]]), m)
        self.assertEqual(v.shape, (3, 1))
        np.testing.assert_allclose(v.T @ m @ v, [[1.0]])
        np.testing.assert_allclose(augment(v, v, m), v)

    def test_consistent_complex_pressure(self):
        xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]])
        x = np.c_[xy, np.zeros(8)]
        p = np.c_[x, 2 * np.ones(8), -np.ones(8)]
        load, _ = pressure(x, np.arange(8)[None], p)
        with self.assertRaises(ValueError):
            pressure(x, np.arange(8)[None], p, neighbors=9)
        f = load.reshape(-1, 3)
        np.testing.assert_allclose(f.sum(0), [0, 0, -8 + 4j], atol=1e-13)
        np.testing.assert_allclose(f[:, 2], (-2 + 1j) * np.repeat([-1.0, 4.0], 4) / 3, atol=1e-13)
        np.testing.assert_allclose(np.cross(x, f).sum(0), 0, atol=1e-13)
