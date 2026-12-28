"""Independent mode and residual checks on a coupled toy model and the 12 kN rig."""

import unittest

import numpy as np

from research.mistuning import botto, botto_fe
from research.mistuning import botto_friction as bf
from research.mistuning import botto_ritz as ritz
from research.mistuning import botto_static as bs


class OpeningModesTest(unittest.TestCase):
    def setUp(self):
        k = np.diag(np.arange(1.0, 11.0))
        k[0, 7] = k[7, 0] = 0.45
        self.case = (
            1e6 * k,
            np.eye(10),
            np.array([0]),
            np.array([2e5]),
            np.array([[False], [True]]),
            lambda v: np.array([0, 2]),
        )

    def test_only_one_extra_direction(self):
        ref = ritz.full(*self.case)
        result = ritz.batch(*self.case)
        ritz.compare(self.case[1], ref, result, strict=True)
        self.assertEqual([x.columns for x in result], [6, 7])
        for i, m in enumerate(result):
            k = self.case[0].copy()
            k[0, 0] -= i * 2e5
            exact = np.linalg.eigvalsh(k)[[0, 2]]
            np.testing.assert_allclose(m.lam, exact, rtol=1e-10)
            self.assertLess(max(m.residual), ritz.TARGET)

    def test_no_silent_acceptance(self):
        with self.assertRaises(RuntimeError):
            ritz.batch(*self.case, order=0)
        raw = ritz.batch(*self.case, order=0, diagnostic=True)
        self.assertGreater(max(raw[1].residual), 1e-4)
        frozen = ritz.batch(*self.case, woodbury=False)
        self.assertLess(max(frozen[1].residual), ritz.TARGET)

    def test_bad_mask_and_unstable_downdate(self):
        k, m, ids, spring, mask, select = self.case
        with self.assertRaises(ValueError):
            ritz.batch(k, m, ids, spring, mask.astype(int), select)
        with self.assertRaises(np.linalg.LinAlgError):
            ritz.batch(k, m, ids, np.array([2e6]), mask, select)

    @unittest.skipUnless(botto.ARCHIVE.is_file(), "Optional 2.43 GB archive required")
    def test_actual_12_kn_endpoints(self):
        data = botto_fe.read(botto.ARCHIVE)
        joint = bf.Contact(data)
        k, ids, _ = bs.rig(joint)
        base = bs.Condensed(k, ids, bf.KN[0])
        curve, case = ritz.problem(data, joint, base, bs.crown(joint, data), 0)
        states = np.sum(curve.opened, axis=1)
        samples = np.array([0, np.argmin(abs(states - 24)), len(states) - 1])
        subset = (*case[:4], case[4][samples], case[5])
        ref = ritz.full(*subset)
        result = ritz.batch(*subset)
        ritz.compare(case[1], ref, result, strict=True)
        np.testing.assert_allclose(result[0].hz, [544.4972, 1443.03465], atol=0.001)
        np.testing.assert_allclose(result[-1].hz, [528.9924, 1403.84173], atol=0.001)
        raw = ritz.batch(*subset, order=0, diagnostic=True)
        self.assertGreater(abs(raw[-1].hz[1] - ref[-1].hz[1]), 20)
