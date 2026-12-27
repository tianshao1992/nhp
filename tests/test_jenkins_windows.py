"""First-harmonic dominance only certifies a subset of the closed windows."""

import unittest
from math import tau
from unittest.mock import patch

import numpy as np

from nhp.forces import jenkins_tangent as jt
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_windows import single_windows


class SingleWindowTests(unittest.TestCase):
    def test_wraparound_repeated_scales_and_exact_cut(self):
        # N=cos(theta)+0.03 sin(2 theta) has the signs of cos(theta).
        x = np.array([0.0, 1, 0, 0, 0.03])
        rows = np.outer([1.0, 1e-6, 1e6, -1.0], x)
        windows = single_windows(rows, np.full(len(rows), 2e-10))
        for i in range(3):
            np.testing.assert_allclose(windows[i], [0.75 * tau, 1.25 * tau], atol=1e-14, rtol=0)
        np.testing.assert_allclose(windows[3], [0.25 * tau, 0.75 * tau], atol=1e-14, rtol=0)
        cut = np.array([[0.0, 0, 1, 0, 0.03]])
        self.assertFalse(single_windows(cut, np.full(1, 2e-10)))

    def test_grazing_two_intervals_and_uncertainty_use_original_solver(self):
        rows = np.array(
            [
                [1.0, 1, 0, 0, 0],
                [-1 + 1e-11, 1, 0, 0, 0],
                [0.2, 0, 0, 1, 0],
                [0.0, 0, 0, 0, 0],
                [0.0, 1, 0, 0.6, 0],
                [0.0, 1, 0, 0.05, 0],
            ]
        )
        tol = np.full(len(rows), 2e-10)
        self.assertEqual(set(single_windows(rows, tol)), {5})
        keep = np.array([0, 2, 3, 4, 5])
        self.assertTrue(jt._windows(rows[0], keep, tol[0], True)[1])
        self.assertEqual(len(jt._windows(rows[2], keep, tol[2], True)[0]), 2)
        q = np.zeros((len(rows), 3, rows.shape[1]))
        q[:, 0] = rows
        law = Law(1.0, 1.0, 0.0, 0.0, 32)
        with self.assertRaises(jt.TangentError):
            jt.project_and_tangent(q, law, fast_windows=True)
        np.testing.assert_allclose(
            jt.project(q, law, fast_windows=True)[1][2], np.arccos(0.2) / np.pi
        )

    def test_random_roots_match_stationary_point_reference(self):
        rng = np.random.default_rng(732)
        for h in (2, 3, 5, 11):
            q = rng.normal(size=(25, 2 * h + 1))
            q[:, 0] *= 0.15
            q[:, 3:] *= 0.02 / h
            keep = np.r_[0, 2 : 2 * h + 2]
            tol = np.full(len(q), 2e-10)
            result = single_windows(q, tol)
            self.assertGreater(len(result), 8)
            for i, window in result.items():
                arcs, grazing = jt._windows(q[i], keep, tol[i], True)
                self.assertFalse(grazing)
                self.assertEqual(len(arcs), 1)
                np.testing.assert_allclose(window, arcs[0], atol=1e-12, rtol=0)

    def test_mixed_path_matches_original_forces_flags_and_tangents(self):
        rng = np.random.default_rng(19)
        q = 0.08 * rng.normal(size=(12, 3, 7))
        q[:, 0, 1] += 2.0
        q[:, 0, 3:] *= 0.05
        q[-1, 0] = [0.05, 0, 0, 1, 0.01, 0, 0]
        law = Law(1, 1, 0.2, 0.27, 64)
        reference = jt.project_and_tangent(q, law)
        with patch.object(jt, "_windows", wraps=jt._windows) as fallback:
            actual = jt.project_and_tangent(q, law, fast_windows=True)
        self.assertGreater(fallback.call_count, 0)
        self.assertLess(fallback.call_count, len(q))
        for expected, got in zip(reference, actual):
            np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-11, equal_nan=False)


if __name__ == "__main__":
    unittest.main()
