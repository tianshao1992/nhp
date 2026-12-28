"""Opening boundaries, independent derivatives and failures in the mistuned H8 ring."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from papers.geometry import MESH
from research.mistuning.contact import SCATTER, Structure
from research.mistuning.contact_survey import (
    _fixed_pressure,
    _minimum,
    harmonic_path,
    pattern,
    survey,
    tangent,
    threshold,
)


def _answer(x, order=3):
    """Equal observed amplitudes can mask two very different contact orbits."""
    state = SimpleNamespace(q=np.full((8, order + 1, 2, 2), x), amplitude=np.ones(8))
    return SimpleNamespace(
        state=state, separation=np.zeros(8), work=np.zeros(8), work_error=0, relative_residual=0
    )


class SurveyTests(unittest.TestCase):
    def test_minimum_off_grid_and_at_cut(self):
        # 3 - cos(theta - phi) - 0.3 cos(2 theta - 2 phi) has minimum 1.7.
        for phi in (0.0, 0.123456789, 5.7):
            t = phi * np.arange(3)
            coeff = np.column_stack((np.cos(t), np.sin(t))) * np.array([3, -1, -0.3])[:, None]
            self.assertAlmostEqual(np.sum(_minimum(coeff) * coeff), 1.7, places=12)
        self.assertEqual(_minimum(np.zeros((4, 2)))[0, 0], 1.0)

    def test_pattern_and_input_validation_before_assembly(self):
        np.testing.assert_array_equal(pattern(-1), np.ones(8))
        for r in range(8):
            np.testing.assert_allclose(pattern(r), np.roll(pattern(0), r))
            self.assertAlmostEqual(pattern(r).mean(), 1)
        for shifts in ([8], [-2], [1.2], []):
            with self.assertRaises(ValueError):
                next(survey([2700], shifts=shifts))
        for freq in ([], [0], [np.inf], [1, 1], [3, 2]):
            with self.assertRaises(ValueError):
                next(survey(freq))
        for h in ([], [3, 0], [1.0]):
            with self.assertRaises(ValueError):
                next(survey([2700], orders=h))
        for b in (np.zeros(8), np.ones(7), np.full(8, np.nan)):
            with self.assertRaises(ValueError):
                threshold(None, b)

    def test_sweep_stops_and_marks_restart(self):
        class Station:
            def __init__(self, index):
                self.index = index

            def solve(self, preload, seed):
                if self.index == 1:
                    raise ArithmeticError("no solution")
                return _answer(self.index if seed is None else seed[0, 0, 0, 0])

        rows = _fixed_pressure([Station(i) for i in range(4)], pattern(0))
        self.assertIn("failure", rows[1]["cold"])
        self.assertNotIn("reverse_gap", rows[1])
        self.assertTrue(rows[2]["up"]["restart"])
        self.assertTrue(rows[0]["down"]["restart"])
        self.assertEqual(rows[3]["cold_gap"], 1.0)
        self.assertEqual(rows[2]["reverse_gap"], 1.0)

    @patch("research.mistuning.contact_survey.threshold", side_effect=ArithmeticError("no bracket"))
    @patch("research.mistuning.contact_survey.Structure")
    def test_condense_once_per_frequency_and_keep_failed_brackets(self, structure, threshold_mock):
        class Frame:
            def __init__(self, f):
                self.hz = f

            def truncate(self, h):
                return self

            def solve(self, preload, seed):
                return _answer(self.hz)

        model = structure.return_value
        model.condense.side_effect = lambda f, h: Frame(f)
        rows = list(survey([2700, 2710], shifts=range(-1, 8), orders=(3, 5)))
        self.assertEqual([c.args for c in model.condense.call_args_list], [(2700, 5), (2710, 5)])
        self.assertEqual(len(rows), 36)
        self.assertEqual(threshold_mock.call_count, 36)
        self.assertTrue(all(r["tangent"]["failure"] == "no bracket" for r in rows))
        self.assertTrue(all(r["up"]["amplitude"] == 1.0 for r in rows))

    def test_order_path_preserves_failure(self):
        class FailedLift:
            kernel = np.zeros((8, 8, 3, 8, 3), complex)

            def truncate(self, h):
                return self

            def solve(self, preload, seed):
                if seed.shape[1] > 4:
                    np.testing.assert_array_equal(seed[:, 4:], 0)
                    raise ArithmeticError("failed high order")
                return _answer(2)

        path = list(harmonic_path(FailedLift(), pattern(1), _answer(2), [3, 5, 7]))
        self.assertEqual([r["order"] for r in path], [3, 5])
        self.assertEqual(path[1]["failure"], "failed high order")


@unittest.skipUnless(
    find_spec("skfem") and MESH.is_file(), "requires cached NDCSI4 H8 mesh and scikit-fem"
)
class OpeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = Structure(SCATTER)
        cls.flex = cls.model.condense(2700, 5)
        cls.b = pattern(1)

    def test_bisect_and_tangent_brackets_overlap(self):
        a = self.flex.truncate(3)
        x, y = threshold(a, self.b), threshold(a, self.b, method="bisect")
        self.assertLessEqual(max(x.lower, y.lower), min(x.upper, y.upper))
        self.assertEqual(x.joints, (5,))
        self.assertEqual(x.joints, y.joints)
        self.assertAlmostEqual(x.mean, 0.101243064, places=7)
        self.assertAlmostEqual(x.slope, 0.000131205, places=8)
        self.assertLess(x.solves, y.solves)
        self.assertLess(x.relative_fe, 1e-8)
        self.assertLess(x.reverse_difference, 1e-6)
        self.assertEqual(x.cold_status, "same")

    def test_complete_tangent_against_reassembled_central_differences(self):
        a = self.flex.truncate(3)
        p = 0.1  # Joint 5 opens. Its compressed tangent differs from the closed estimate.
        y = a.solve(p * self.b)
        dp, df = tangent(a, y, p, self.b)
        eps, step = 1e-6, 0.005
        left, right = [a.solve((p + s * eps) * self.b, seed=y.state.q) for s in (-1, 1)]
        np.testing.assert_allclose(dp, (right.minimum - left.minimum) / (2 * eps), atol=1e-5)
        left, right = [
            self.model.condense(2700 + s * step, 3).solve(p * self.b, seed=y.state.q)
            for s in (-1, 1)
        ]
        np.testing.assert_allclose(df, (right.minimum - left.minimum) / (2 * step), atol=2e-8)

    def test_up_and_back_recover_the_same_orbit(self):
        p = 0.1 * self.b
        start = self.flex.truncate(3).solve(p)
        rows = list(harmonic_path(self.flex, p, start, [3, 5]))
        self.assertEqual([r["order"] for r in rows], [3, 5, 3])
        self.assertLess(rows[-1]["return_gap"], 1e-6)
        self.assertLess(rows[1]["opening_change"], 2e-5)
        self.assertGreater(rows[0]["omitted_residual"], 0)
        self.assertIsNone(rows[1]["omitted_residual"])
        self.assertEqual(rows[1]["joints"], [5])

    def test_similar_axial_levels_can_hide_two_contact_states(self):
        p = 0.5 * pattern(-1)
        anchor = self.model.condense(3380, 3).solve(p)
        flex = self.model.condense(3240, 5)
        a = flex.truncate(3)
        closed = a.solve(p)
        separated = a.solve(p, seed=anchor.state.q)
        self.assertLess(abs(closed.state.amplitude.max() - separated.state.amplitude.max()), 0.03)
        self.assertEqual(closed.separation.max(), 0)
        self.assertGreater(separated.separation.min(), 0.45)
        self.assertGreater(np.max(abs(closed.state.q - separated.state.q)), 20)
        self.assertGreater(separated.work.sum(), 2.5 * closed.work.sum())
        rows = list(harmonic_path(flex, p, separated, [3, 5]))
        self.assertGreater(rows[0]["omitted_residual"], 0.01)
        self.assertLess(rows[1]["opening_change"], 1e-4)
        self.assertLess(rows[-1]["return_gap"], 1e-6)
