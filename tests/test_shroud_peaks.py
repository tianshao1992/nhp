"""Load derivatives and a local forced peak, with no downloaded results."""

import unittest
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
from math import tau
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy import sparse

from nhp.forces.jenkins import Law
from nhp.harmonic.distributed import PhaseGrid
from nhp.harmonic.jenkins import pairs
from papers.geometry import MESH
from papers.shroud import (
    Anchor,
    Case,
    Sector,
    Surface,
    field_adjoint,
    field_slope,
    recover,
    response_slope,
    sectors,
    surface,
)

study = import_module("papers.2006_direct_resonance.distributed")
continuous = import_module("papers.2006_direct_resonance.continuous")


class FieldTests(unittest.TestCase):
    def setUp(self):
        # Two coincident contact rows, unequal areas. All coordinates excited.
        self.hz = 106.0
        self.frames = []
        self.modes = []
        for parity in (0, 1):
            values = np.array([1.2, 1.5, 1.8]) * 1e6 * (1 + 0.2 * parity)
            rows = np.vstack([np.eye(3), np.eye(3), [0.5, 0.7, 1]])
            self.frames.append(
                Sector(
                    sparse.eye(3, format="csr"),
                    sparse.diags(values, format="csr"),
                    sparse.csr_matrix(rows),
                    np.array([0.0, 0.0, 0.5]),
                )
            )
            self.modes.append((values, rows))
        face = Surface(np.array([0.4, 0.6]), sparse.eye(6, format="csr"))
        self.model = Anchor(
            face,
            Law(0.5, 0.4, 0.32, 0.3, 48),
            self.maps(self.hz),
            self.modes,
            self.hz,
            PhaseGrid(2),
        )

    def maps(self, hz):
        return [self.frames[h % 2].direct(h * tau * hz) for h in range(4)]

    def test_all_contact_slopes_use_one_dual_and_no_direct_parameter_columns(self):
        from nhp.harmonic import distributed

        with patch.object(distributed, "_parameter_columns", side_effect=AssertionError):
            total = study.evaluate(self.model, self.hz)
            separate = study.evaluate(self.model, self.hz, by_point=True)
        self.assertIsNone(total.local)
        self.assertEqual(total.slopes, separate.slopes)
        self.assertEqual(set(separate.local), {"kn", "kt", "mu", "preload"})
        for key, values in separate.local.items():
            self.assertAlmostEqual(total.slopes[key], values.sum(), places=13)

    def test_frequency_and_five_total_derivatives(self):
        hz = self.hz
        m = replace(self.model, law=replace(self.model.law, preload=0.11))
        point = study.evaluate(m, hz)
        case = point.case
        self.assertTrue(np.any(case.orbit.opened > 0))
        self.assertTrue(np.any(case.orbit.slipped))
        eq = m.balance(hz)
        q = pairs(case.orbit.displacement.reshape(eq.free.shape))
        col = field_slope(self.frames, hz, case)
        np.testing.assert_allclose(col.ravel(), m.slope(hz, case.orbit.reaction), atol=1e-12)
        approx = (np.array(self.maps(hz + 1e-4)) - np.array(self.maps(hz - 1e-4))) / 2e-4
        np.testing.assert_allclose(approx, response_slope(m.modes, hz, 3), atol=1e-11, rtol=1e-8)

        # Deliberately corrupt the anchor. The adjoint still uses exact field actions.
        bad = replace(m, base=[1.02 * a for a in m.base]).balance(hz).linearize(q)
        grad = study.gradient(case)
        with self.assertRaises(ArithmeticError):
            field_adjoint(self.frames, hz, case, bad, grad, limit=0)
        slopes, hist = field_adjoint(self.frames, hz, case, bad, grad)
        self.assertLess(hist[-1], 1e-9)
        self.assertGreater(hist[0], 1e-5)
        for key, d in slopes.items():

            def amplitude(step):
                law = m.law if key == "hz" else replace(m.law, **{key: getattr(m.law, key) + step})
                f = hz + step if key == "hz" else hz
                # Independent fresh receptance and one new periodic solution at each side.
                return study.evaluate(
                    replace(m, base=self.maps(f), ref=f, law=law), f, point
                ).amplitude

            fd = (amplitude(1e-5) - amplitude(-1e-5)) / 2e-5
            self.assertAlmostEqual(d, point.slopes[key], delta=2e-9)
            self.assertAlmostEqual(d, fd, delta=1e-5)

    def test_local_preloads_match_independent_rebalanced_difference_and_full_dual(self):
        d = np.array([1.0, -2 / 3])
        m = replace(self.model, law=replace(self.model.law, preload=0.11), preload_offset=0.04 * d)
        pt = study.evaluate(m, self.hz, by_point=True)
        eq = m.balance(self.hz)
        q = pairs(pt.case.orbit.displacement.reshape(eq.free.shape))
        full, _ = field_adjoint(
            self.frames, self.hz, pt.case, eq.linearize(q), study.gradient(pt.case), by_point=True
        )
        for k, values in pt.local.items():
            np.testing.assert_allclose(values, full[k], atol=1e-10)
            self.assertAlmostEqual(values.sum(), pt.slopes[k], delta=1e-10)
        for direction in (d, *np.eye(2)):
            values = [
                study.evaluate(
                    replace(m, preload_offset=m.preload_offset + a * direction), self.hz, pt
                ).amplitude
                for a in (-1e-5, 1e-5)
            ]
            fd = (values[1] - values[0]) / 2e-5
            self.assertAlmostEqual(pt.local["preload"] @ direction, fd, delta=1e-6)
        for bad in ([1, np.nan], np.eye(2), [1j, 2]):
            with self.assertRaises(ValueError):
                study.verify(self.frames, self.model, pt, preload_direction=bad)
        [(_, row)] = recover(self.frames, self.hz, [pt.case])
        self.assertLess(row["balance_uJ"], 1e-8)

    def test_constant_receptance_sweep_cannot_create_a_peak_by_resetting_pressure(self):
        # No modal increment. All three frequencies must give the same amplitude.
        flat = replace(self.model, modes=[(lam, np.zeros_like(v)) for lam, v in self.modes])
        tilted = replace(flat, grid=PhaseGrid(2, 0.034), preload_offset=np.array([0.18, -0.12]))
        center = study.evaluate(tilted, self.hz)
        self.assertGreater(abs(center.amplitude - study.evaluate(flat, self.hz).amplitude), 1e-5)
        points = study.sweep(flat, center, count=1)
        np.testing.assert_allclose([a for _, a in points], center.amplitude, atol=1e-10, rtol=0)

    def test_two_sided_peak_check_rejects_a_slope_jump(self):
        def corner(_, f, seed):
            point = study.Point(f, None, {"hz": 1 if f < 100 else -1}, 0)
            return point

        with (
            patch.object(study, "evaluate", corner),
            self.assertRaisesRegex(ArithmeticError, "Corner"),
        ):
            study.peak(self.model, 100)
        with self.assertRaises(ValueError):
            study.peak(self.model, 100, width=0)
        with self.assertRaises(ValueError):
            study.minimum(self.model, 100, bounds=(0.1, 0.11))

    def test_replay_requires_the_same_time_origin(self):
        case = study.evaluate(self.model, self.hz).case
        [(a, row)] = recover(self.frames, self.hz, [case])
        self.assertLess(row["balance_uJ"], 1e-8)
        wrong = Case(a.surface, a.law, a.orbit)
        with self.assertRaises(ArithmeticError):
            list(recover(self.frames, self.hz, [wrong]))

    def test_envelope_relocates_both_neighbor_peaks(self):
        model = continuous.continuous(self.model)
        self.assertIsNone(model.grid.axis)

        def curve(m, f, seed=None):
            # A(f,p) = 1 − (f−106−45p)² + p², with p relative to the minimum.
            p = m.law.preload - 0.321
            x = f - 106 - 45 * p
            case = SimpleNamespace(law=m.law)
            return SimpleNamespace(
                hz=f,
                case=case,
                amplitude=1 - x * x + p * p,
                slopes={"hz": -2 * x, "preload": 90 * x + 2 * p},
            )

        seed = curve(self.model, 106.01)
        with patch.object(continuous, "evaluate", curve):
            path = continuous.trough(model, seed)
        np.testing.assert_allclose([p.hz for p in path], [105.55, 106, 106.45], atol=1e-9, rtol=0)
        np.testing.assert_allclose([p.amplitude for p in path], [1.0001, 1, 1.0001], atol=1e-11)
        with self.assertRaises(ValueError):
            continuous.trough(model, seed, step=0)
        with self.assertRaises(ValueError):
            continuous.stationary(self.model, seed)

    def test_continuous_stationarity_does_not_certify_a_minimum_in_frequency(self):
        model = continuous.continuous(self.model)

        def bowl(m, f, seed):
            return SimpleNamespace(hz=f, amplitude=(f - 106) ** 2, slopes={"hz": 2 * (f - 106)})

        with patch.object(continuous, "evaluate", bowl):
            with self.assertRaisesRegex(ArithmeticError, "maximum"):
                continuous.stationary(model, SimpleNamespace(hz=106.2))


@unittest.skipUnless(
    MESH.is_file() and find_spec("skfem"), "requires cached H8 mesh and scikit-fem"
)
class BladeTests(unittest.TestCase):
    def test_peak_rebalanced_on_continuous_history(self):
        frames, model, guess, _ = study.prepare(1, 3, 128)
        seed = study.peak(model, guess, width=0.85)
        corrected = continuous.continuous(model)
        point = continuous.stationary(corrected, seed)
        self.assertAlmostEqual(point.hz, 2805.436555, delta=3e-5)
        self.assertAlmostEqual(point.amplitude, 7.12239013, delta=2e-6)
        self.assertGreater(abs(point.hz - seed.hz), 0.005)
        check = study.verify(frames, corrected, point)
        self.assertLess(abs(check["full_dA_dhz"]), 2e-8)
        self.assertAlmostEqual(check["full_dA_dkn"], 1.3201e-5, delta=1e-7)

    def test_locked_peak_and_two_grid_origins(self):
        frames, w, x = sectors(1)
        modes = [a.modes() for a in frames]
        base = [frames[h % 2].direct(h * tau * 2800) for h in range(4)]
        model = Anchor(
            surface(x, w, 0), Law(0.22, 0.10, 3, 0.3, 128), base, modes, 2800, PhaseGrid(2)
        )
        p = study.peak(model, 2805.5, width=0.85)
        self.assertAlmostEqual(p.hz, 2805.42637, delta=3e-5)
        self.assertAlmostEqual(p.amplitude, 7.12410, delta=1e-5)
        check = study.verify(frames, model, p)
        self.assertLess(abs(check["full_dA_dhz"]), 2e-8)
        self.assertAlmostEqual(check["full_dA_dpreload"], p.slopes["preload"], delta=2e-6)
        # Fixed grid: 2805.4 Hz is a local maximum, or a valley, depending on the grid.
        for axis, offset in [(None, 0), (None, np.pi / 128), (2, np.pi / 128)]:
            grid = PhaseGrid(axis, offset)
            current = replace(model, grid=grid)
            values = [study.evaluate(current, f, p).amplitude for f in [2805.2, 2805.4, 2805.6]]
            if axis is None and offset:
                self.assertLess(values[1], max(values[0], values[2]))
            else:
                self.assertGreater(values[1], max(values[0], values[2]))
