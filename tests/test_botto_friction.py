"""Finite-pressure dovetail modes, exact standing waves and load-wise validation."""

import unittest

import numpy as np

from nhp.forces.analytic.friction import prepare
from nhp.forces.friction import Friction
from research.mistuning import botto, botto_fe, standing
from research.mistuning import botto_friction as bf


class StandingTest(unittest.TestCase):
    def test_event_projection_and_phase_reflection(self):
        # Includes a needed stick offset, grazing, lift-off without and with slip.
        b = np.array([0, 0.8, 0.8, 1, 1, 1.7, 1.7, 1.7])
        e = np.array([0, 0.35, 0.51, 0.4, 0.6, 0.35, 0.68, 1.2])
        for sign in (-1, 1):
            actual = np.stack(standing.jenkins(1, sign * b, e, 0.4))
            law = Friction([0, 1], 1, 1, 1, 0.4, integration="event")
            for j in range(len(e)):
                q = np.zeros((2, 2, 2))
                q[1, 0] = [e[j], sign * b[j]]
                fc, fs = prepare(law, q, 64, matrix_free=True).force[1]
                np.testing.assert_allclose(actual[:, j], [fc[1], fc[0], -fs[0]], atol=1e-12)
            self.assertTrue(
                np.array_equal(actual[2] == 0, [True, True, False, True, False, True, True, False])
            )

    def test_constant_normal_work_and_threshold(self):
        e = np.linspace(0, 2, 101)
        _, _, loss = standing.jenkins(1, 0, e, 0.3)
        # ∮ T dx = 4 μp (A - μp/kt)+ with kt=1.
        np.testing.assert_allclose(np.pi * e * loss, 1.2 * np.maximum(e - 0.3, 0), atol=1e-14)
        _, _, y = standing.jenkins(1, 0, np.nextafter(0.3, 1.0), 0.3)
        self.assertGreater(y, 0)

    def test_iwan_limits_and_quadrature(self):
        s = 1e-5
        _, t, w = standing.iwan(1, 0, s, 0.4)
        self.assertAlmostEqual((s - t) / s**2, 1 / (6 * 0.4), places=5)
        self.assertAlmostEqual(w / (s - t), 4 / (3 * np.pi), places=5)
        b, e = np.meshgrid([0, 0.9, 1, 2], [0, 0.1, 0.4, 0.6, 1, 2])
        # Independent integration over the entire ensemble, without splitting at yield.
        u = (np.arange(8192) + 0.5) / 8192
        all_mu = 0.6 * (1 - u * u)
        full = np.mean(standing.jenkins(1, b[..., None], e[..., None], all_mu), axis=-1)
        np.testing.assert_allclose(standing.iwan(1, b, e, 0.4), full, atol=1e-7)

    def test_invalid_motion(self):
        for fun in (standing.jenkins, standing.iwan):
            for args in (
                (1, 1j, 1, 0.4),
                (1, np.inf, 1, 0.4),
                (0, 0, 1, 0.4),
                (1, 1, -1, 0.4),
                (1, 1, 1, 0),
            ):
                with self.assertRaises(ValueError):
                    fun(*args)


class DovetailProjectionTest(unittest.TestCase):
    def test_frozen_mode_and_interpolation(self):
        a, b = [bf.Mode(p, 100, 2, 0.1, 1, np.array([0.2]), np.array([1.0])) for p in (1.0, 3.0)]
        m = bf.interpolate([a, b], 2.0)
        slip = m.thresholds()[1]
        x = m.response([0.5 * slip, 2 * slip], law=standing.jenkins)
        np.testing.assert_allclose(x[0], 0, atol=1e-12)
        self.assertLess(x[1, 0], 0)
        self.assertGreater(x[1, 1], 0)
        with self.assertRaises(ValueError):
            m.response(0)
        with self.assertRaises(ValueError):
            bf.interpolate([a, b], 4.0)

    def test_exclude_complete_load_and_ignore_1b_and_loss(self):
        def row(mode, load, f):
            return bf.Decay(mode, 1, load, 2.0, np.array([2.0, 1.0]), np.array([[f, 0]]))

        rows = [row(2, 1, -1), row(2, 1, -1), row(2, 2, -2), row(1, 3, -999)]
        trials = np.tile([[-1, 1000], [-2, 0]], (4, 1, 1))
        choice, mean = bf.withheld(rows, trials)
        np.testing.assert_array_equal(choice, [1, 1, 0, 0])
        np.testing.assert_allclose(mean[:, 0], [-2, -2, -1, -4 / 3])
        with self.assertRaisesRegex(ValueError, "training"):
            bf.withheld(rows[:2], trials[:2])

    @unittest.skipUnless(botto.ARCHIVE.is_file(), "Optional 2.43 GB archive required")
    def test_actual_jump_coordinates_and_bending(self):
        data = botto_fe.read(botto.ARCHIVE)
        model = bf.Contact(data)
        self.assertEqual(model.T.shape, (1968, 1266))
        # Opposite axial reactions on the two sides. Recover unit normal and tangential work.
        pairs = data["CONNECTIVITY"].astype(int) - 1
        normals = np.repeat([[1, 0, -1], [1, 0, 1], [-1, 0, -1], [-1, 0, 1]], 33, axis=0) / np.sqrt(
            2
        )
        q = np.random.default_rng(47).normal(size=1266)
        u = model.T @ q
        rel = u[pairs[:, 3:]] - u[pairs[:, :3]]
        local = q[-396:].reshape(132, 3)
        # Stored face coordinates give a 1.30e-8 rad direction error from ideal 45°.
        error = abs(np.sum(rel * normals, axis=1) - local[:, 0])
        self.assertLess(max(error / np.linalg.norm(local, axis=1)), 1.5e-8)
        np.testing.assert_allclose(np.sum(rel**2, axis=1), np.sum(local**2, axis=1), atol=1e-12)
        shapes = model.shapes(6, 12000, bf.KN[0], bf.KT[0])
        np.testing.assert_allclose([m.hz for m in shapes], [544.4972, 1443.03465], atol=0.001)
        np.testing.assert_allclose(shapes[1].thresholds(), [110.928, 154.293, 380.124], atol=0.001)
        m = shapes[1]
        np.testing.assert_allclose(m.response(6.61, law=standing.jenkins), 0, atol=1e-12)
        self.assertGreater(m.response(6.61)[1], 0)
