"""Local resonance search against closed-form viscously damped responses."""

import unittest
from math import sqrt

from nhp import (
    FrequencySweep,
    HarmonicBalance,
    HarmonicLoad,
    HBConfig,
    Model,
    PeakNotFound,
    PeakSearch,
)
from nhp.forces import Cubic

WINDOW = FrequencySweep(start=1.7, stop=2.3, endpoints=True, arc_len=0.05)


def oscillator(stiffness=4.0, backend="analytic"):
    return HarmonicBalance(
        Model(K=stiffness, C=0.4, M=1),
        HarmonicLoad((0,), sine=1, dc=-2),
        Cubic((0,), k=0),
        HBConfig(1, 64, backend),
    )


class PeakSearchTests(unittest.TestCase):
    def test_linear_peak_and_signed_waveform(self):
        # A = 1 / hypot(k - ω², cω), with a negative static displacement −2/k.
        omega = sqrt(4 - 0.4**2 / 2)
        amplitude = 1 / (0.4 * sqrt(4 - 0.4**2 / 4))
        for backend in ("analytic", "ad"):
            p = oscillator(backend=backend)
            for harmonic, expected in ((1, amplitude), (None, amplitude - 0.5)):
                with self.subTest(backend=backend, harmonic=harmonic):
                    search = PeakSearch(WINDOW, harmonic=harmonic, step=0.01, check_step=1e-4)
                    point = search.solve(p, 1.9)
                    self.assertEqual(point.kind, "stationary")
                    self.assertAlmostEqual(point.frequency, omega, places=8)
                    self.assertAlmostEqual(point.amplitude, expected, places=8)
                    self.assertLess(point.residual, 1e-8)
                    self.assertLess(abs(point.slope), 1e-7)
                    self.assertGreater(point.left.slope, 0)
                    self.assertLess(point.right.slope, 0)
                    self.assertGreater(
                        point.amplitude, max(point.left.amplitude, point.right.amplitude)
                    )

    def test_observe_a_global_dof_outside_the_force_element(self):
        # K [1,2]ᵀ = 4 [1,2]ᵀ. Static offsets are +0.2 and −0.1.
        p = HarmonicBalance(
            Model(K=[[8, -2], [-2, 5]], C=[[0.4, 0], [0, 0.4]], M=[[1, 0], [0, 1]]),
            HarmonicLoad((0, 1), sine=[1, 2], dc=[1.8, -0.9]),
            Cubic((0,), k=0),
            HBConfig(1, 64, "analytic"),
        )
        peak = PeakSearch(WINDOW, dof=1, harmonic=1).solve(p, 2.05)
        signed = PeakSearch(WINDOW, dof=1, harmonic=None).solve(
            p, 2.05, coefficients=peak.coefficients
        )
        self.assertAlmostEqual(peak.amplitude, 2 / (0.4 * sqrt(3.96)), places=8)
        self.assertAlmostEqual(signed.amplitude, peak.amplitude - 0.1, places=8)
        self.assertAlmostEqual(peak.frequency, signed.frequency, places=8)

    def test_no_interior_peak(self):
        # Raising k moves the resonance outside the window. An endpoint is not a peak.
        search = PeakSearch(WINDOW, harmonic=1)
        with self.assertRaises(PeakNotFound):
            search.solve(oscillator(9), 2.0)
        points = list(search.trace(oscillator, [4, 9, 10], 1.9, max_jump=0.2, refinements=0))
        self.assertEqual([p.parameter for p in points], [4, 9, 10])
        self.assertIsNotNone(points[0].peak)
        for point in points[1:]:
            self.assertIsNone(point.peak)
            self.assertIsNone(point.segment)
            self.assertIsInstance(point.status, str)

    def test_invalid_configuration_and_indices(self):
        p = oscillator()
        for kwargs in (
            {"step": 0},
            {"check_step": -0.1},
            {"harmonic": 0},
            {"harmonic": 1.5},
            {"dof": 0.5},
            {"harmonic": 2},
            {"dof": 1},
            {"dof": -1, "harmonic": None},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PeakSearch(WINDOW, **kwargs).solve(p, 1.9)

    def test_sweep_failure_and_invalid_grids(self):
        search = PeakSearch(FrequencySweep(1.7, 2.3, endpoints=True, arc_len=0.01, max_points=1))
        (result,) = search.trace(oscillator, [9], 2.0, max_jump=0.1)
        self.assertEqual(result.status, "sweep_failed")
        self.assertTrue(result.restarted)
        self.assertIsNone(result.peak)
        for grid in ([], [4, 4], [4, 3, 4], [4, float("nan")]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                list(search.trace(oscillator, grid, 2.0, max_jump=0.1))

    def test_segment_resets_after_missing_case(self):
        search = PeakSearch(WINDOW)
        steps = list(
            search.trace(lambda i: oscillator(9 if i == 2 else 4), [3, 2, 1], 2.0, max_jump=0.1)
        )
        self.assertEqual([s.status for s in steps], ["start", "no_peak", "resumed"])
        self.assertEqual([s.segment for s in steps], [1, None, 2])
