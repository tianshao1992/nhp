"""The weakest high-block solve matters even when the truncation term is tiny."""

import contextlib
import io
import unittest

import numpy as np

from nhp.fem.batch_band import batch_band, grid_peaks
from nhp.fem.mistuning import WaveBasis
from research.mistuning import arrangement, layout_batch


class BatchBandTests(unittest.TestCase):
    def test_subgrid_peak_switch_and_boundary_fallback(self):
        t = np.linspace(-2, 2, 9)
        # Blade 1 wins on the grid but blade 2 has a higher off-grid peak.
        power = np.stack([12 - t**2, 12.01 - (t - 0.21) ** 2, 9 + t, np.zeros_like(t)], axis=1)
        amp = np.sqrt(power)[None]
        copy = amp.copy()
        f, y = grid_peaks(10 + t, amp)
        self.assertEqual(amp.max(axis=1).argmax(), 0)
        self.assertEqual(y.argmax(), 1)
        np.testing.assert_allclose(y**2, [[12, 12.01, 11, 0]], atol=1e-13)
        np.testing.assert_allclose(f, [[10, 10.21, 12, 8]])
        np.testing.assert_array_equal(amp, copy)
        for grid, invalid in [(t**2, amp), (t, -amp), (t[:4], amp[:, :4]), (t, amp[0])]:
            with self.assertRaises(ValueError):
                grid_peaks(grid, invalid)

    def test_visible_secondary_peak_can_beat_the_largest_sample(self):
        grid = np.arange(11, dtype=float)
        power = np.maximum(64 - (grid - 2) ** 2, 64.1 - (grid - 8.45) ** 2)
        other = 64.05 - (grid - 5) ** 2
        amp = np.sqrt(np.column_stack((power, other)))
        self.assertEqual(amp[:, 0].argmax(), 2)
        self.assertEqual(amp.max(axis=0).argmax(), 1)
        for scale in (1.0, 1e-180, 1e180):
            y = scale * np.stack((amp, amp[:, ::-1]))
            freq, peak = grid_peaks(grid, y)
            np.testing.assert_allclose(freq, [[8.45, 5], [5, 8.45]], atol=1e-12, rtol=0)
            np.testing.assert_allclose((peak / scale) ** 2, [[64.1, 64.05], [64.05, 64.1]])
            np.testing.assert_array_equal(peak.argmax(axis=1), [0, 1])

    def test_multiple_peaks_keep_equal_earliest_maximum_and_unfitted_edges(self):
        grid = np.arange(11, dtype=float)
        twin = np.maximum(64 - (grid - 2.25) ** 2, 64 - (grid - 8.25) ** 2)
        edge = twin.copy()
        edge[0] = 65
        y = np.sqrt(np.column_stack((twin, edge, np.full(11, 2), np.zeros(11))))
        freq, height = grid_peaks(grid, y[None])
        np.testing.assert_allclose(freq, [[2.25, 0, 0, 0]], atol=1e-12)
        np.testing.assert_allclose(height**2, [[64, 65, 2, 0]], atol=1e-12)

    def test_competing_resonances_match_the_analytical_peak_on_the_finer_grid(self):
        # The unforced high coordinate has zero truncation error. A wrong
        # winner here is caused by peak selection, not by the pencil solve.
        lam = (2 * np.pi * np.array([517.0358874474507, 540.1962583723621, 528.96, 1700])) ** 2
        d = np.diag((1 + 0.01j) * lam)
        f = 1e-6 * lam
        f[-1] = 0
        c = np.array([[1, 1.0047380489345275, 0, 0], [0, 0, 1.0270139202681972, 0]])
        errors = []
        for count in (251, 501, 1001):
            grid = np.linspace(503.76, 553.76, count)
            out = batch_band(d[None], f, c, 3, grid, recover=True)
            direct = (f / (d.diagonal() - (2 * np.pi * grid[:, None]) ** 2)) @ c.T
            np.testing.assert_allclose(out.response[0], direct, rtol=1e-11, atol=1e-16)
            if count == 251:
                self.assertEqual(abs(direct).max(axis=0).argmax(), 1)
            freq, peak = grid_peaks(grid, abs(out.response))
            self.assertEqual(peak.argmax(), 0)
            self.assertAlmostEqual(freq[0, 0], 540.46, delta=2e-5)
            errors.append(abs(peak[0, 0] * 1e6 - 102.7193616257441))
        self.assertLess(errors[0], 1e-4)
        self.assertLess(errors[-1], errors[0])

    def test_peak_filter_keeps_large_interpolation_gains(self):
        # The sampled edge is highest. A cutoff of 96% would miss
        # the higher interior peak even with the concavity guard.
        p = 0.95606
        amp = np.array([1, 0, 0, p * np.sqrt(0.5), p, p * np.sqrt(1 - 1e-6), 0])
        x = np.arange(-2, 3)
        coeff = np.polynomial.Polynomial.fit(x, amp[-5:] ** 2, 4)
        roots = [r.real for r in coeff.deriv().roots() if np.isreal(r) and abs(r) < 1]
        self.assertEqual(len(roots), 1)
        t = roots[0]
        self.assertLess(coeff.deriv(2)(t), 0)
        self.assertGreater(coeff(t), 1)
        for scale in (1.0, 1e180, 1e-180):
            data = np.stack([amp, amp[::-1]], axis=1)[None] * scale
            f, y = grid_peaks(np.arange(7), data)
            np.testing.assert_allclose(f, [[4 + t, 2 - t]], atol=1e-10, rtol=0)
            np.testing.assert_allclose(y / scale, np.sqrt(coeff(t)), rtol=3e-15)

    def test_close_power_values_retain_double_precision_and_channel_order(self):
        x = np.arange(11)
        powers = [
            np.maximum(64 - (x - 2.375) ** 2, 64 + delta - (x - 8.375) ** 2)
            for delta in (-2e-9, 0, 2e-9)
        ]
        data = np.sqrt(np.stack(powers, axis=1))[None]
        f, amp = grid_peaks(x, data)
        np.testing.assert_allclose(f, [[2.375, 2.375, 8.375]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(amp**2, [[64, 64, 64 + 2e-9]], atol=1e-12, rtol=0)

    def test_quartic_power_and_nonconcave_fallback(self):
        t = np.arange(-2, 3, dtype=float)
        q = t - 0.37
        power = np.stack([64 - q**2 + 0.07 * q**3 - 0.02 * q**4, [3, 1, 4, 2, 3]], axis=1)
        hz, y = grid_peaks(5 + t, np.sqrt(power)[None])
        np.testing.assert_allclose(hz, [[5.37, 5]], atol=1e-10)
        np.testing.assert_allclose(y, [[8, 2]], atol=1e-12)

    def test_shortlist_excludes_controls_and_deduplicates_tails(self):
        peak = np.array([4, 9, 2, 8, 5, 3, 7, 6])
        rows = dict(peak=peak, second=peak - [0, 0, 0, 0, 1, 2, 1, 0.5])
        np.testing.assert_array_equal(layout_batch.shortlist(rows, 1), [0, 5, 6, 7])
        rows["second"][-1] = 7
        with self.assertRaises(ValueError):
            layout_batch.shortlist(rows)

    def test_full_complex_balance_readout_and_order(self):
        rng = np.random.default_rng(250)
        d = np.diag([32.0, 40, 60, 340, 450, 600]) + (0.1 + 0.3j) * rng.normal(size=(3, 6, 6))
        f = rng.normal(size=6) + 1j * rng.normal(size=6)
        c = rng.normal(size=(2, 6)) + 0.4j
        hz = np.array([1.04, 0.80, 0.92, 1.01])
        exact = np.array(
            [[np.linalg.solve(a - np.eye(6) * (2 * np.pi * h) ** 2, f) for h in hz] for a in d]
        )
        ref = d.copy()
        for mixed in (False, True):
            result = batch_band(d, f, c, 3, hz, mixed=mixed, recover=True)
            np.testing.assert_allclose(result.state, exact, rtol=1e-8, atol=1e-11)
            np.testing.assert_allclose(result.response, exact @ c.T, rtol=1e-8, atol=1e-11)
            y = result.state
            r = y @ d.transpose(0, 2, 1) - y * (2 * np.pi * hz[:, None]) ** 2 - f
            direct = np.linalg.norm(r, axis=2) / np.linalg.norm(f)
            self.assertTrue(np.all(direct <= result.residual + 1e-12))
            self.assertLess(result.residual.max(), 1e-8)
            np.testing.assert_array_equal(d, ref)
        self.assertIsNone(batch_band(d, f, c, 3, hz).state)

    def test_reject_inaccurate_mixed_inverse_with_tiny_truncation(self):
        # D_HH is nearly rank one yet far enough from the extremely narrow sweep.
        d = np.array([np.diag([50.0, 1000.0, 1000.01])])
        d[0, 1, 2] = d[0, 2, 1] = 1000.0
        hz = np.array([0.0, 1e-6])
        f = np.array([1.0, 1.0, -1.0])
        good = batch_band(d, f, np.eye(3), 1, hz, recover=True)
        self.assertLess(good.residual.max(), 1e-8)
        with self.assertRaises(ArithmeticError):
            batch_band(d, f, np.eye(3), 1, hz, mixed=True)

    def test_shift_roundoff_and_singularity_in_lower_precision(self):
        # Subtraction of the squared frequency is lost in the eliminated block.
        m = float(2**55)
        d = np.array([[[m + 16, m], [m, m]]])
        hz = np.sqrt([0, 1, 2]) / (2 * np.pi)
        with self.assertRaises(ArithmeticError):
            batch_band(d, [1, 0], np.eye(2), 1, hz, recover=True)
        # A nonsingular double-precision block can be exactly singular after casting.
        a = np.array([np.diag([1.0, 1.0, 1.0 + 2.0**-25])])
        a[0, 1, 2] = a[0, 2, 1] = 1.0
        with self.assertRaises(ArithmeticError):
            batch_band(a, np.ones(3), np.eye(3), 1, [0.0, 1e-11], mixed=True)

    def test_checks_on_grid_and_spectrum(self):
        d = np.diag([1.0, 2.0 + 0.01j, 8.0])[None, :, :]
        c = np.eye(3)
        f = np.ones(3)
        with self.assertRaises(ArithmeticError):
            batch_band(d, f, c, 1, [0, 1 / np.pi])
        for bad in ([], [1, 1], [1, np.nan], [-1, 0], [3j, 0]):
            with self.assertRaises(ValueError):
                batch_band(d, f, c, 1, bad)
        for invalid in (-1, 0, 3, True, 1.5):
            with self.assertRaises(ValueError):
                batch_band(d, f, c, invalid, [0, 1])
        with self.assertRaises(ValueError):
            batch_band(d, np.zeros(3), c, 1, [0, 1])

    def test_tied_blades_are_not_labeled_as_a_switched_control(self):
        ref = dict(
            peak=np.ones(2),
            second=np.array([1.0, 0.9]),
            frequency=np.array([3.0, 4.0]),
            blade=np.array([2, 2]),
        )
        row = dict(ref, blade=np.array([1, 2]), frequency=np.array([4.0, 4.0]))
        self.assertEqual(layout_batch.compare_screen(ref, row), 1)
        row["blade"][1] = 1
        with self.assertRaises(AssertionError):
            layout_batch.compare_screen(ref, row)

    def test_fixed_band_grid_is_shared_by_batch_interpolation_and_cpu_check(self):
        lam = (2 * np.pi * np.array([[510.0, 1600.0], [528.0, 1810.0], [544.0, 1620.0]])) ** 2
        basis = WaveBasis(lam, np.eye(6) * 1e4, np.ones_like(lam), np.ones_like(lam))
        feedback = np.zeros((6, 6))
        patterns = np.array([[0.01, -0.05, 0.02]])
        target = np.linspace(*arrangement.BAND, 251)
        stored = target.astype(np.float32)
        original = stored.copy()
        model = layout_batch.LayoutBatch(basis, feedback, stored)
        np.testing.assert_array_equal(model.hz, target)
        row = layout_batch.screen(model, patterns, interpolate=True)
        with contextlib.redirect_stdout(io.StringIO()):
            ref = arrangement.screen(basis, feedback, patterns, stored)
        layout_batch.compare_screen(ref, row)
        self.assertLess(max(layout_batch.audit(model, basis, feedback, patterns)), 1e-8)
        np.testing.assert_array_equal(stored, original)

        changed = stored.copy()
        changed[20] = np.nextafter(changed[20], np.float32(np.inf))
        for invalid in (changed, target.astype(np.float16), target + 1j, [], target[:-1]):
            with self.assertRaises(ValueError):
                layout_batch.LayoutBatch(basis, feedback, invalid)

        # Interior-only requests denote the actual values supplied, not a full grid.
        system = basis.system(patterns[0], arrangement.EO)
        with contextlib.redirect_stdout(io.StringIO()):
            arrangement.compare(system, feedback, np.arange(0, 6, 2), stored[10:-10], repeats=1)

    def test_nonuniform_full_band_is_not_resampled_for_raw_sweeps(self):
        grid = np.array([503.76, 510.0, 511.0, 513.0, 542.0, 553.76])
        lam = (2 * np.pi * np.array([[510.0, 1600.0], [528.0, 1810.0]])) ** 2
        basis = WaveBasis(lam, np.eye(4), np.ones_like(lam), np.ones_like(lam))
        model = layout_batch.LayoutBatch(basis, np.zeros((4, 4)), grid)
        np.testing.assert_array_equal(model.hz, grid)
        self.assertEqual(model.solve(np.zeros((1, 2))).response.shape, (1, 6, 2))
        with self.assertRaisesRegex(ValueError, "uniform"):
            layout_batch.screen(model, np.zeros((1, 2)), interpolate=True)

    def test_blade_pattern_permutation_and_partial_last_batch(self):
        rng = np.random.default_rng(82)
        lam = (
            2
            * np.pi
            * np.array([[510.0, 1600.0], [528.0, 1810.0], [528.0, 1810.0], [544.0, 1620.0]])
        ) ** 2
        a = rng.normal(size=(8, 8))
        blade = 1e4 * a.T @ a
        basis = WaveBasis(lam, blade, rng.normal(size=lam.shape), rng.normal(size=lam.shape))
        feedback = 1e2j * rng.normal(size=(8, 8))
        hz = np.linspace(*arrangement.BAND, 31)
        patterns = arrangement.layouts(np.array([0.01, -0.05, 0.02, 0]), 3, 196)
        model = layout_batch.LayoutBatch(basis, feedback, hz)
        for mixed in (True, False):
            got = layout_batch.screen(model, patterns, chunk=3, mixed=mixed)
            extra = layout_batch.screen(model, patterns, chunk=3, mixed=mixed, interpolate=True)
            for key in got:
                np.testing.assert_array_equal(extra[key], got[key])
            self.assertTrue(np.all(extra["estimated_peak"] >= got["peak"]))
            with contextlib.redirect_stdout(io.StringIO()):
                ref = arrangement.screen(basis, feedback, patterns, hz)
            for key in ["blade", "frequency", "peak", "second"]:
                np.testing.assert_allclose(got[key], ref[key], rtol=1e-9)
            self.assertTrue(
                np.all(layout_batch.audit(model, basis, feedback, patterns, mixed=mixed) < 1e-8)
            )
        with self.assertRaises(ValueError):
            model.matrices(np.ones((3, 2)))
        with self.assertRaises(ValueError):
            model.matrices(-np.ones_like(patterns))
        with self.assertRaises(ValueError):
            layout_batch.screen(model, patterns, chunk=0)
