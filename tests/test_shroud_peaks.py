"""Load derivatives and a local forced peak, with no downloaded results."""

import unittest
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
from math import tau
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


@unittest.skipUnless(
    MESH.is_file() and find_spec("skfem"), "requires cached H8 mesh and scikit-fem"
)
class BladeTests(unittest.TestCase):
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
