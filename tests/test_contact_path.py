"""Local shroud-port transfer and a real fold. Never fetch data for a test."""

import unittest
from importlib.util import find_spec

import numpy as np

from papers.geometry import MESH
from research.mistuning.contact import SCATTER, Structure
from research.mistuning.contact_path import ShroudBranch, adjacent_roots, transfer
from research.mistuning.contact_slice import minimum_normal
from research.mistuning.contact_starts import guesses, trial


class FrequencyTests(unittest.TestCase):
    def test_grazing_is_not_clipped(self):
        q = np.zeros((16, 2, 2))
        q[3, :, 1] = [3, 4]
        for threshold in (-1e-5, 0.0, 1e-5):
            self.assertAlmostEqual(minimum_normal(q, preload=1.1 + threshold), threshold)
        with self.assertRaises(ValueError):
            trial(None, -1)

    def test_derivative_per_hz_and_dc(self):
        rng = np.random.default_rng(13)
        modes = [np.linspace(1e6, 5e6, 8), *rng.normal(size=(2, 24, 8))]
        for harmonic in (0, 1, 3):
            a, b = transfer(modes, 150, harmonic)
            self.assertEqual(a.shape, (8, 3, 8, 3))
            step = 1e-4
            lo, hi = (transfer(modes, 150 + sign * step, harmonic)[0] for sign in (-1, 1))
            np.testing.assert_allclose((hi - lo) / (2 * step), b, rtol=2e-6, atol=1e-10)
            if not harmonic:
                np.testing.assert_array_equal(b, 0)
        with self.assertRaises(ValueError):
            ShroudBranch([modes] * 3)
        with self.assertRaises(ValueError):
            ShroudBranch([modes] * 4, scale=0)
        with self.assertRaises(ValueError):
            adjacent_roots(None, 3240)


@unittest.skipUnless(
    find_spec("skfem") and MESH.is_file(), "requires cached NDCSI4 H8 mesh and scikit-fem"
)
class ShroudPathTests(unittest.TestCase):
    def test_independent_fixed_frequency_start(self):
        from papers.mistuning import Ring

        full = Structure(SCATTER).condense(3228.0, 3)
        seeds = guesses(Ring(full.kernel))
        first = next(seeds)
        self.assertEqual(first.shape, (8, 4, 2, 2))
        # One seed that was missed by varying the EO4 normal load alone.
        q = trial(full, 97)
        self.assertAlmostEqual(np.linalg.norm(q), 23.16259, places=4)

    def test_frequency_column_and_two_hits_on_full_matrices(self):
        model = Structure(SCATTER)
        branch = ShroudBranch.build(model)
        points, turn, end = branch.first_fold()
        self.assertAlmostEqual(branch.frequency(turn.state), 3258.92597, places=4)
        x = points[0].state
        for row in (x, turn.state):
            for compact, dense in zip(branch.linearize(row), branch.dense(row), strict=True):
                np.testing.assert_allclose(compact, dense, atol=1e-11)
        _, _, column = branch.linearize(x)
        step = np.zeros_like(x)
        step[-1] = 1e-4
        fd = (branch.linearize(x + step)[0] - branch.linearize(x - step)[0]) / (2 * step[-1])
        np.testing.assert_allclose(fd, column, rtol=1e-5, atol=1e-9)
        hz = 3258.925
        path = points + list(
            branch.follow(end, lambda p: branch.frequency(p.state) < hz, step=0.2, limit=10)
        )
        hits = branch.sections(path, [hz, 3258.927])
        self.assertEqual(len(hits["turn"]), 1)
        self.assertEqual(hits[3258.927], [])
        left, right = hits[hz]
        self.assertGreater(left.tangent[-1], 0)
        self.assertLess(right.tangent[-1], 0)
        self.assertGreater(np.linalg.norm(left.state - right.state), 1e-3)
        full = model.condense(hz)
        for hit in hits[hz]:
            result = branch.verify(hit, full)
            self.assertLess(result.relative_residual, 1e-8)
            self.assertLess(result.work_error, 1e-7)
        with self.assertRaises(ValueError):
            branch.verify(turn, full)
