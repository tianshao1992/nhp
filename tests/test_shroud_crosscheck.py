"""Shooting and odd HB on matched coordinates, plus the optional H8 sector."""

import unittest
from importlib import import_module
from importlib.util import find_spec

import numpy as np

from examples.shroud.stability import KN, KT, MU, Cycle, at_preload, record
from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare
from research.shroud.mesh import OUT

check = import_module("examples.2016_periodic_stability.shroud")


def reference(low, high, n=1024):
    return record(Cycle(at_preload(3240, 0.31, low, high), n).solve())


class ShroudCrosscheckTests(unittest.TestCase):
    def test_odd_projection_matches_opposing_event_histories(self):
        row = reference(1.5, 2.5)
        q, residual = check.odd_balance(row, 7)
        self.assertLess(residual, 1e-10)
        np.testing.assert_array_equal(q[::2], 0)
        law = Friction((0, 1), KT, KN, 0.31, MU, integration="event")
        direct = prepare(law, q, 128)
        opposite = prepare(law, -q, 128)
        difference = (direct.force - opposite.force) / 2
        np.testing.assert_allclose(difference[::2], 0, atol=1e-13)
        np.testing.assert_allclose(difference[1::2], direct.force[1::2], atol=1e-13)
        odd = np.arange(q.size).reshape(q.shape)[1::2].ravel()
        take = np.ix_(odd, odd)
        np.testing.assert_allclose(direct.jacobian[take], opposite.jacobian[take], atol=1e-13)
        with self.assertRaises(ValueError):
            check.odd_balance(row, 4)

    def test_alignment_and_high_order_recover_large_branch_phase(self):
        row = reference(2.9, 3.1, n=8192)
        aligned, miss = check.align_recontact(row)
        self.assertLess(miss, 1e-8)
        self.assertAlmostEqual(aligned["preload_N"], row["preload_N"], places=11)
        target = check.seed(aligned, 1)[1]
        low, _ = check.odd_balance(row, 3)
        high, _ = check.odd_balance(row, 31)
        error = np.linalg.norm(high[1] - target)
        self.assertLess(error, 5e-7)
        self.assertLess(error, np.linalg.norm(low[1] - target) / 30)
        self.assertLess(error, np.linalg.norm(high[1] - check.seed(row, 1)[1]) / 50)

    @unittest.skipUnless(
        find_spec("skfem") and (OUT / "simple_blade_disc.inp").is_file(),
        "requires scikit-fem and the cached NDCSI4 mesh",
    )
    def test_sector_preserves_three_distinct_normal_responses(self):
        values = []
        for bounds in ((0.1, 1.5), (1.5, 2.5), (2.9, 3.1)):
            row = reference(*bounds)
            q, residual = check.sector_balance(row, 5)
            self.assertLess(residual, 1e-9)
            self.assertGreater(np.linalg.norm(q[::2]), 1e-7)
            self.assertGreater(q[1, :, 1] @ check.seed(row, 1)[1, :, 1], 0)
            values.append(np.linalg.norm(q[1, :, 1]))
        np.testing.assert_allclose(values, [1.56813, 3.16781, 19.29059], rtol=1e-5)
