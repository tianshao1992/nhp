"""同一位移上分离预警与验收 / Compare probes without changing PCG stopping."""

import unittest
from importlib.util import find_spec

import numpy as np
from numpy.testing import assert_allclose

from nhp.fem import PCG
from research.sparse_solvers.compliance import measure, references, specimen


@unittest.skipUnless(find_spec("skfem"), "Optional H8")
class ProbeTests(unittest.TestCase):
    def test_weak_rotation_needs_more_than_the_translation_subspace(self):
        a, modes, physical, loads = specimen(12, 2, 1e-10, 1e-7)
        refs = references(a, loads)
        solver = PCG(a)
        rows = list(
            measure(
                solver,
                loads["rotation"],
                refs["rotation"],
                modes,
                physical,
                rtol=1e-6,
                goal=1e-6,
                extra=2,
            )
        )
        self.assertTrue(all(r["balanced"] and r["ref_ok"] for r in rows))
        self.assertTrue(all(r["error"] > 1e-5 for r in rows))
        self.assertEqual(len({r["solve_ms"] for r in rows}), 1)
        checks = {r["probe"]: r for r in rows}
        self.assertLess(checks["Rigid3"]["signal"], 1e-6)
        self.assertGreater(checks["Rigid6"]["signal"], 1e-5)
        self.assertTrue(checks["Rigid6"]["passed"])
        self.assertFalse(checks["Cycle"]["passed"])
        self.assertEqual(checks["Enriched"]["extra_steps"], 2)
        self.assertFalse(checks["Enriched"]["extra_converged"])

    def test_failed_primal_and_untrusted_reference_cannot_pass(self):
        a, modes, physical, loads = specimen(5, 1, 0, 1e-5)
        self.assertEqual((a != a.T).nnz, 0)
        ref = references(a, loads)["tip_z"]
        f = loads["tip_z"]
        assert_allclose(ref["reference"], f @ np.linalg.solve(a.toarray(), f))
        for steps, trusted in [(1, True), (500, False)]:
            estimate = ref if trusted else dict(ref, ref_residual=1.0)
            rows = list(
                measure(PCG(a), f, estimate, modes, physical, rtol=1e-8, goal=1e-6, maxiter=steps)
            )
            self.assertTrue(all(r["ref_ok"] == trusted and not r["passed"] for r in rows))
            self.assertTrue(all(r["balanced"] == (steps > 1) for r in rows))
            self.assertIn("Bend", {r["probe"] for r in rows})

    def test_control_and_unrepresentable_shift(self):
        *_, loads = specimen(3, 1, 1e-8, 0)
        self.assertEqual(list(loads), ["control"])
        with self.assertRaises(ArithmeticError):
            specimen(3, 1, 1e-25, 1e-7)
        with self.assertRaises(ValueError):
            specimen(3, 1, -1, 1e-7)
