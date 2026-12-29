"""Checks for the measured Jenkins histories and their independent references."""

import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

from research.cuda_fem import warp_contact as bench


class ContactBenchmarkTests(unittest.TestCase):
    def test_matrix_free_comparator_matches_local_tangents_and_perturbed_force(self):
        cfg = bench.HBConfig(5, 128, "analytic")
        laws, d, v = bench._fixture(6, cfg)
        evaluate = bench._numpy_operator(laws, cfg)
        force, product = evaluate(d, v)
        expected, jacobian_product = bench._reference(laws, cfg, d, v)
        np.testing.assert_allclose(force, expected, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(product, jacobian_product, rtol=1e-11, atol=1e-12)
        step = 1e-4
        difference = (evaluate(d + step * v, v)[0] - evaluate(d - step * v, v)[0]) / (2 * step)
        np.testing.assert_allclose(product, difference, rtol=1e-7, atol=1e-10)
        # The third element stays open throughout the cycle.
        np.testing.assert_array_equal(product[:, 4:6], 0)

    def test_work_check_rejects_inconsistent_reaction(self):
        cfg = bench.HBConfig(3, 128, "analytic")
        fe, ports, loads = bench.chain(4)
        law = bench.Friction((0, 1), 2.0, 4.0, 0.15, 0.3)
        b = np.zeros((4, 2), complex)
        b[1] = [1, -1j]
        result = bench.ContactHarmonics(fe, ports, loads).solve(1.4, b, law, cfg)
        args = fe, loads, b, 1.4, law, cfg.samples
        state = bench._state(result, *args)
        self.assertGreater(state["contact_work"], 0)
        with self.assertRaisesRegex(ArithmeticError, "work"):
            bench._state(replace(result, reaction=1.01 * result.reaction), *args)

    @unittest.skipUnless(find_spec("warp"), "Optional warp-lang required")
    def test_warp_cpu_paths_and_trial_accounting(self):
        mixed = bench.batch(3, "cpu", 1)
        field = bench.field("cpu", 1)
        for row, reference in ((mixed, "numpy"), (field, "lm")):
            for method in ("warp", reference):
                self.assertEqual(len(row["trials_ms"][method]), 1)
                self.assertEqual(row["median_ms"][method], row["trials_ms"][method][0])
        self.assertLess(mixed["warp_jvp_max_abs"], 1e-10)
        self.assertLess(field["warp"]["full_error"], 1e-8)
        self.assertLess(field["warp"]["work_defect"], 1e-8)
        self.assertEqual(field["warp"]["open_samples"], 51)
        self.assertEqual(field["warp"]["limit_samples"], 58)
        self.assertGreater(field["warp"]["sliding_samples"], 0)
        self.assertLessEqual(field["warp"]["sliding_samples"], 58)


if __name__ == "__main__":
    unittest.main()
