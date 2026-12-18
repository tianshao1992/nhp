"""Prescribed negative damping on the axial H8 mode, without aerodynamic data."""

import unittest
from importlib import import_module
from importlib.util import find_spec
from math import tau

import numpy as np

from research.shroud.mesh import OUT

lco = import_module("examples.2014_flutter_sensitivity.shroud")


class FlutterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.checks = lco.study()

    def test_work_and_event_projection(self):
        self.assertEqual(lco.work(0, 0.01), (0, 0))
        self.assertEqual(lco.work(1.0, 0.01)[1], 0.0)
        for r in self.rows:
            self.assertLess(abs(r["supply_uJ"] - r["loss_uJ"]), 1e-10)
            self.assertLess(r["event_defect_N"], 1e-10)
            a = r["first_um"]

            def net(x):
                gain, loss = lco.work(x, r["gamma"])
                return gain - loss

            step = 1e-5 * a
            self.assertAlmostEqual(
                r["net_slope_N"], (net(a + step) - net(a - step)) / (2 * step), delta=1e-7
            )

    def test_autonomous_return_and_slow_flow_classification(self):
        self.assertEqual(len(self.rows), 62)
        for r in self.rows:
            self.assertLess(r["closure_um"], 1e-10)
            self.assertLess(r["time_work_defect_uJ"], 1e-10)
            self.assertLess(abs(r["first_um"] / r["time_first_um"] - 1), 0.003)
            self.assertLess(abs(r["Hz"] / r["time_Hz"] - 1), 0.0001)
            self.assertEqual(r["stable"], r["branch"] == "small")
            self.assertEqual(r["stable"], r["multiplier"] < 1)

    def test_branch_sensitivities_and_coulomb_scaling(self):
        self.assertEqual({r["parameter"] for r in self.checks}, {"p", "kt", "mu", "gamma"})
        for r in self.checks:
            np.testing.assert_allclose(
                [r["dA_um"], r["df_Hz"]], [r["fd_dA_um"], r["fd_df_Hz"]], atol=1e-8, rtol=1e-6
            )
        for branch in ("small", "large"):
            a, f = lco.balance(branch, 0.01)[0]
            np.testing.assert_allclose(lco.balance(branch, 0.01, p=2 * lco.PRELOAD)[0], [2 * a, f])
            np.testing.assert_allclose(lco.balance(branch, 0.01, mu=2 * lco.MU)[0], [2 * a, f])

    def test_singular_and_unphysical_inputs(self):
        r, critical = lco.threshold()
        a = lco.MU * lco.PRELOAD / (lco.KT * r)
        supplied, lost = lco.work(a, critical)
        self.assertAlmostEqual(supplied, lost)
        for gamma in (0, critical, 2 * critical):
            with self.assertRaises(ValueError):
                lco.balance("small", gamma)
        for field in ("p", "mu", "kt"):
            with self.assertRaises(ValueError):
                lco.balance("large", 0.01, **{field: 0})

    @unittest.skipUnless(
        find_spec("skfem") and (OUT / "simple_blade_disc.inp").is_file(),
        "requires scikit-fem and the cached NDCSI4 mesh",
    )
    def test_open_h8_modal_input(self):
        from examples.shroud.model import modes

        m = modes(4)
        self.assertAlmostEqual(np.sqrt(m.values[0]) / tau, lco.FT, delta=1e-5)
        np.testing.assert_allclose(1e-6 / abs(m.shapes[0, 0]) ** 2, lco.MT, rtol=1e-7)
