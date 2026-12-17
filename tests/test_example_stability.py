"""Small independent regression checks for the 2015–18 SDOF examples."""

import unittest
from importlib import import_module
from math import tau

import numpy as np

from examples.stability_support import (
    FIGURE,
    amplitude,
    contact_spectrum,
    duffing_branches,
    friction_model,
    projected,
    real_parts,
    solve,
    variational,
)

split = import_module("examples.2015_symmetry_breaking.run")
periodic = import_module("examples.2016_periodic_stability.run")
sensitivity = import_module("examples.2017_stability_sensitivity.run")
boundary = import_module("examples.2018_instability_boundary.run")


class StabilityExamples(unittest.TestCase):
    def test_symmetry_breaking(self):
        model = split.build()
        low, high = 13.5 * tau, 13.7 * tau
        w, q = split.crossing(model, low, solve(model, low), high, solve(model, high))
        self.assertAlmostEqual(w / tau, 13.601856, places=5)
        self.assertLess(abs(split.even_mode(model, w, q)), 1e-6)
        rho, defect, _ = variational(model, w, q)
        self.assertLess(defect, 1e-8)
        self.assertAlmostEqual(rho, 1.0, places=6)
        _, x = split.symmetry_split(model, w, q)
        self.assertGreater(abs(x[0, 0].item()), 1e-4)

    def test_three_orbits(self):
        p, solutions = duffing_branches()
        np.testing.assert_allclose(
            list(map(amplitude, solutions)), [0.40327, 5.68909, 6.03420], atol=1.0e-5
        )
        np.testing.assert_allclose(
            [max(real_parts(p, 17, q)) for q in solutions],
            [-FIGURE / 2, 1.719224, -FIGURE / 2],
            atol=1.0e-5,
        )
        y, ivp = periodic.perturbation(p, 17, solutions[1], np.linspace(0, 0.5, 21))
        self.assertLess(max(abs(y - ivp)) / max(abs(ivp)), 1e-4)

    def test_friction_memory(self):
        p = friction_model()
        stick, slip = list(contact_spectrum(p, [9.0, 10.95]))
        self.assertIsNone(stick[2])
        w, q, state, z, defect = slip
        self.assertLess(abs(amplitude(q) - state[0]), 3e-5)
        self.assertLess(defect, 1e-7)
        np.testing.assert_allclose(z.real, [-5.14113, -1.35339], atol=2e-5)
        pair, dz = projected(p, w, q)
        self.assertGreater(max(abs(pair - z)), 0.5)
        analytic = dz(sensitivity.change(p, w, q, "mu"))
        other = friction_model(0.30001)
        shifted = projected(other, w, solve(other, w, q))[0]
        np.testing.assert_allclose(analytic, (shifted - pair) / 1.0e-5, rtol=2.0e-4)

    def test_stability_derivatives(self):
        rows = sensitivity.check()
        self.assertLess(max(r["max_error"] for r in rows), 1.0e-7)
        self.assertAlmostEqual(rows[1]["analytic_alpha2"], 0.07743218, places=6)

    def test_boundary(self):
        cusp = boundary.cubic_boundary(FIGURE)
        self.assertAlmostEqual(cusp["k3"], 0.01688454, places=7)
        self.assertLess(cusp["defect"], 1.0e-8)
        for seed, omega in [(boundary.LOW, 6.997425), (boundary.HIGH, 8.129779)]:
            state, item = boundary.gap_boundary(seed)
            self.assertAlmostEqual(state[0], omega, places=5)
            self.assertLess(abs(item["alpha"]), 1.0e-7)
            for target in (-0.2, 0.2):
                _, item = boundary.gap_boundary(state, sigma=target)
                self.assertAlmostEqual(item["alpha"], target, places=6)
