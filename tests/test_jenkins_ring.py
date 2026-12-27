"""Physical ring, Fourier block identity and incremental energy about stick/slip."""

import unittest
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec

import numpy as np

from nhp.analysis.jenkins_cycle import SwitchError, Variation
from papers.geometry import MESH

study = import_module("papers.2018_instability_boundary.jenkins_ring")
hz, law = study.base.HZ, study.base.LAW


def synthetic():
    """Two generic modes and two unequally weighted contact points per sector."""
    rng = np.random.default_rng(65)
    shape = (8, 2, 3, 2)
    b = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    values = rng.uniform(0.8, 1.5, (8, 2)) * (2 * np.pi * hz) ** 2
    b[[0, 4]] = b[[0, 4]].real
    for i in (1, 2, 3):
        b[8 - i] = b[i].conj()
        values[8 - i] = values[i]
    nominal = study.base.Modes(
        values[[0, 4]], b[[0, 4]].real, rng.normal(size=(2, 2)), np.array([0.2, 0.8])
    )
    return study.Ring(nominal, values, b)


class RingTests(unittest.TestCase):
    def test_elastic_energy_and_all_spatial_phases(self):
        ring = synthetic()
        real = ring.physical(hz, law)
        T = study.split(2, 2)
        energy = np.zeros_like(real.linear, dtype=complex)
        for r in range(4):
            pair = ring.block(r, hz, law)
            np.testing.assert_allclose(T[r] @ real.linear, pair.linear @ T[r], atol=1e-13, rtol=0)
            energy += T[r].conj().T @ study.metric(pair, ring.weights(hz, 2)) @ T[r]
        w = study.metric(real, ring.weights(hz, 8))
        np.testing.assert_allclose(energy, w, atol=1e-13, rtol=0)
        self.assertGreater(np.linalg.eigvalsh(w)[0], 0)
        # A physical perturbation sees the same force jump and energy in each chart.
        rng = np.random.default_rng(22)
        z = rng.normal(size=real.size)
        x, v, c = np.split(z, [real.n, 2 * real.n])
        k = ring.values[[0, 4, 1, 1, 2, 2, 3, 3]].ravel() / (2 * np.pi * hz) ** 2
        pressure = real.normal @ x
        shear = real.elastic @ x + c.reshape(-1, 2)
        elastic = pressure**2 / law.kn + (shear**2).sum(axis=1) / law.kt
        direct = v @ v + k @ (x * x) + ring.weights(hz, 8) @ elastic
        self.assertAlmostEqual(z @ w @ z, direct, places=11)
        for bad in (-1, 4):
            with self.assertRaises(ValueError):
                ring.block(bad, hz, law)

    def test_entry_and_sliding_energy_identity(self):
        """Check both the discontinuity and the rate without a time integrator."""
        b = np.array([[[0.2, 0.5], [0.4, -0.7], [-0.6, 1.0]]]) * (1 + 0.3j)
        d = np.array([0.02, 0.04])
        weight = 0.7
        u, p = np.array([0.6, 0.8]), np.array([-0.8, 0.6])
        v = Variation([1.0, 2.0], d, b, [weight], law)
        W = study.metric(v, np.array([weight]))
        z = np.array([0.5, 0.2, -0.1, 0.3, -0.2, 0.1]) * (1 - 0.4j)
        speed = np.array([0.7, 0.4])
        radius, lam = 0.9, 0.6
        for frozen in (False, True):
            if frozen:
                v.limit.fill(0.0)

            def energy(y):
                return np.vdot(y, W @ y).real

            projected = z.copy()
            v.entry(projected[:, None], 0, u)
            dr = v.limit[0] @ z[:2]
            shear = v.elastic[0] @ z[:2] + z[4:]
            gain = weight / law.kt * (abs(dr) ** 2 - abs(u @ shear) ** 2)
            self.assertAlmostEqual(energy(projected) - energy(z), gain, places=12)
            self.assertAlmostEqual(
                abs(u @ (v.elastic[0] @ z[:2] + projected[4:]) - dr), 0, places=12
            )
            phi = p @ shear / radius
            dl = (u @ v.elastic[0] - v.limit[0]) @ z[2:4] + (p @ speed) * phi
            rate = -d @ (abs(z[2:4]) ** 2) - weight / law.kt * (
                np.real(np.conj(dr) * dl) + lam * radius * abs(phi) ** 2
            )
            flow = projected[:, None]
            change = v.linear @ flow
            v.slide(
                change,
                flow,
                np.array([0]),
                np.array([radius]),
                u[None],
                speed[None],
                np.array([lam]),
            )
            self.assertAlmostEqual(np.vdot(projected, W @ change[:, 0]).real, rate, places=12)
            if frozen:
                self.assertLessEqual(gain, 0)
                self.assertLessEqual(rate, 0)

    def test_energy_gain_uses_singular_values(self):
        phi = np.array([[0.5, 1.0], [0.0, 0.5]])
        weight = np.diag([4.0, 1.0])
        result = study.gain(phi, weight, 1)
        self.assertAlmostEqual(result.rho, 0.5)
        self.assertGreater(result.one, 2.0)
        self.assertLess(result.two, result.one**2)
        self.assertAlmostEqual(result.vector @ weight @ result.vector, 1.0)
        y = phi @ result.vector
        self.assertAlmostEqual(y @ weight @ y, result.one**2)

    @unittest.skipUnless(find_spec("skfem") and MESH.is_file(), "needs scikit-fem and H8")
    def test_all_96_real_states_and_a_transient_direction(self):
        ring = study.modes(2, 2)
        system, shot, _ = study.base.solve(ring.nominal)
        with self.assertRaisesRegex(SwitchError, "closed orbit"):
            study.arcs(system, replace(shot, end=shot.end + 0.001))
        paths = study.arcs(system, shot)
        matrices, gains, frozen = study.blocks(ring, system, shot, paths, hz)
        self.assertAlmostEqual(gains[0].rho, shot.radius, places=9)
        self.assertAlmostEqual(gains[1].one, gains[3].one, places=9)
        self.assertGreater(gains[1].one, 1.005)
        self.assertLess(max(g.rho for g in gains), 0.99)
        self.assertLess(max(g.two for g in gains), 0.99)
        self.assertLess(max(g.one for g in frozen), 0.99)
        for g in gains:
            self.assertLessEqual(g.fixed, g.one + 1e-12)
            self.assertLessEqual(g.impulse, g.fixed + 1e-12)
        ref = study.audit(ring, system, shot, paths, hz, matrices, gains, newmark_steps=[2048])
        self.assertEqual((ref["states"], ref["events"]), (96, 128))
        self.assertLess(ref["spectrum"], 1e-8)
        self.assertLess(ref["operator"], 1e-8)
        self.assertLess(ref["difference"], 1e-7)
        self.assertAlmostEqual(ref["measured"], gains[1].one, places=7)
        self.assertAlmostEqual(ref["newmark_2048"], gains[1].one, places=4)
