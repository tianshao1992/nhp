"""8-sector HB checks against sparse solves, AD, phase and finite differences."""

import unittest
from importlib.util import find_spec
from math import tau
from pathlib import Path

import numpy as np
import torch

from examples.shroud.model import Joint, modes, problem
from examples.shroud.response import amplitude, contact, peak, peak_derivative, slope, solve
from research.shroud.mesh import INPUTS, OUT

MESH = OUT / Path(INPUTS[8][0]).name


@unittest.skipUnless(MESH.is_file() and find_spec("skfem"), "cached H8 mesh and scikit-fem")
class ResponseTests(unittest.TestCase):
    def test_phase_order_and_reference_flexibility(self):
        joint = Joint(3, 1, 24, 1)
        g = joint.transfer(0)[0]
        for h in range(4):
            np.testing.assert_allclose(g[h], modes(h).static[:2], atol=1e-12)
        for nd in (1, 4):
            ref = modes(nd).direct(2800 * tau)[:2]
            corrected = Joint(1, nd, 24, 1).transfer(2800 * tau)[0][1]
            self.assertLess(np.linalg.norm(corrected - ref) / np.linalg.norm(ref), 1e-4)

    def test_dynamic_condensation_derivatives(self):
        b = problem(0.5, eo=1)
        w = b.scalar(2800 * tau)
        for f, df in (
            (b.matrix, b.linear.get_DADw),
            (b.linear.get_DADw, b.linear.get_D2ADw2),
            (b.forcing, b.fl.get_dfdw),
            (b.fl.get_dfdw, b.fl.get_d2fdw2),
        ):
            numerical = (f(w + 0.01) - f(w - 0.01)) / 0.02
            torch.testing.assert_close(df(w), numerical, rtol=2e-6, atol=1e-10)

    def test_open_stick_and_partial_contact(self):
        for p, mode in ((-1, "open"), (60, "stick")):
            b = problem(p)
            q = solve(b, 2800)
            self.assertAlmostEqual(contact(b, q)[mode], 1.0)
            g = b.linear.transfer(2800 * tau)[0][1]
            k = np.diag([0.1, 0.22]) if p > 0 else np.zeros((2, 2))
            exact = np.linalg.solve(np.eye(2) + g[:, :2] @ k, g[:, 2])
            c, s = q.reshape(-1, 2, 2)[1].numpy()
            np.testing.assert_allclose(c - 1j * s, exact, rtol=1e-8)
        b = problem(0.05)
        q = solve(b, 2800)
        state = contact(b, q)
        self.assertTrue(0.36 < state["open"] < 0.38)
        self.assertGreater(state["loss_uJ"], 0.5)
        self.assertAlmostEqual(sum(state[k] for k in ("open", "stick", "slip")), 1)

    def test_ad_and_analytic_and_recomputed_peak(self):
        b = problem(2.3)
        hz, q = peak(b, 2780, solve(b, 2780))
        np.testing.assert_allclose([hz, amplitude(q) / 2], [2780.646764, 6.784335], rtol=1e-6)
        auto = problem(2.3, derivatives="ad")
        other = solve(auto, hz)
        torch.testing.assert_close(other, q, rtol=1e-7, atol=1e-8)
        for case in (b, auto):
            _, j = case.equilibrium(q, case.scalar(tau * hz), True, frequency=True)
            if case is b:
                exact = j
            else:
                torch.testing.assert_close(j, exact, rtol=1e-8, atol=1e-9)
        for name, p, step in [("n0", 2.3, 1e-4), ("mu", 0.3, 2e-5)]:
            sensitivity = peak_derivative(b, hz, q, name)
            self.assertAlmostEqual(slope(b, hz, q, name) / 2, sensitivity[1], places=7)
            values = []
            for s in (-1, 1):
                varied = b.with_parameters(**{name: p + s * step})
                f, x = peak(varied, hz, q)
                values.append([f, amplitude(x) / 2])
            np.testing.assert_allclose(
                np.diff(values, axis=0)[0] / (2 * step), sensitivity, atol=1e-6, rtol=2e-5
            )
