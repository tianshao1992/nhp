"""同一位移上分离预警与验收 / Compare probes without changing PCG stopping."""

import unittest
from fractions import Fraction
from importlib.util import find_spec

import numpy as np
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix, eye

from nhp.fem import PCG
from research.sparse_solvers.compliance import measure, references, specimen
from research.sparse_solvers.enclosure import certified_compliance, within_interval_goal


class EnclosureTests(unittest.TestCase):
    def test_one_endpoint_exceeds_target_even_when_centre_passes(self):
        self.assertTrue(within_interval_goal(1.125, 1.0, 1.0, 0.125))
        self.assertFalse(within_interval_goal(1.125, np.nextafter(1.0, 0.0), 1.0, 0.125))
        self.assertFalse(within_interval_goal(1.0, 0.0, 1.0, 0.125))

    def test_enclose_exact_rational_compliance_and_check_shift(self):
        d, e = 2**-40, 2**-24
        a = csr_matrix([[1, 1 - d], [1 - d, 1]])
        f = np.array([[1 + e, 1], [1 - e, 1]])
        x = np.linalg.solve(a.toarray(), f)
        common = 2 / (2 - Fraction(d))
        exact = [common + 2 * Fraction(e) ** 2 / Fraction(d), common]
        for u in (x, np.zeros_like(x)):
            intervals = certified_compliance(a, f, u, 0.5 * d)
            for (lo, hi), target in zip(intervals, exact, strict=True):
                self.assertLessEqual(Fraction(float(lo)), target)
                self.assertGreaterEqual(Fraction(float(hi)), target)
        with self.assertRaises((ArithmeticError, np.linalg.LinAlgError)):
            certified_compliance(a, f, x, 2 * d)

    def test_rounded_cholesky_cannot_fake_exact_positive_definiteness(self):
        # A − I is singular even when a rounded Cholesky happens to succeed.
        a = csr_matrix([[3.0, 2.0], [2.0, 3.0]])
        f = np.ones((2, 1))
        with self.assertRaises((ArithmeticError, np.linalg.LinAlgError)):
            certified_compliance(a, f, f, 1.0)
        for bad in (eye(513, format="csr"), a.astype(np.float32), a.tocsc()):
            with self.assertRaises(ValueError):
                certified_compliance(bad, f, f, 0.5)
        with self.assertRaises(ValueError):
            certified_compliance(a, f, f.astype(np.complex128), 0.5)


@unittest.skipUnless(find_spec("skfem"), "Optional H8")
class ProbeTests(unittest.TestCase):
    def test_integer_reference_and_initial_coarse_direction(self):
        a, modes, physical, loads = specimen(4, 1, 1e-10, 1e-7)
        ref = references(a, loads, floor=5e-11)["rotation"]
        self.assertGreater(ref["ref_lower"], 0)
        self.assertLess(ref["ref_upper"] - ref["ref_lower"], 1e-9)
        rows = list(
            measure(
                PCG(a, coarse=physical),
                loads["rotation"],
                ref,
                modes,
                physical,
                rtol=1e-6,
                goal=1e-6,
            )
        )
        self.assertTrue(all(r["ref_ok"] and r["balanced"] and r["error"] < 1e-6 for r in rows))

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
