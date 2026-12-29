"""Small continuation problems exercising sweep, export and CLI contracts."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from scipy.io import loadmat

from demo.basics.run import main
from nhp import HarmonicBalance, HBConfig
from nhp.continuation import FrequencySweep, ParameterSweep, SweepLimit
from nhp.continuation.branch import _endpoint
from nhp.forces import Cubic, Gap
from nhp.harmonic import Model
from nhp.loads import HarmonicLoad
from nhp.local import NewtonSolver, SolverError
from nhp.tools.Results import gap_records, save_mat


def oscillator(derivatives="analytic"):
    model = Model(K=40, C=0.4, M=1)
    load = HarmonicLoad((0,), sine=10)
    return HarmonicBalance(
        model, load, Cubic((0,), k=2), HBConfig(harmonics=2, samples=32, derivatives=derivatives)
    )


def mat_contents(sweep):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "results" / "response.mat"
        save_mat(sweep, path)
        return loadmat(path)


class SweepTests(unittest.TestCase):
    def test_secant_predicts_the_initial_branch_before_correcting(self):
        # A long, converged fixed-frequency jump from the initial state can
        # switch from the middle to the high root, or the unique to the low root.
        def root(w, index):
            d, g = 40 - w**2, 0.4 * w
            roots = np.roots([2.25, 3 * d, d**2 + g**2, -100])
            y = sorted(z.real for z in roots if abs(z.imag) < 1e-10)[index]
            return np.array([0.0, 0.0, -g * y / 10, (d + 1.5 * y) * y / 10])

        for method in ("analytic", "ad"):
            p = HarmonicBalance(
                Model(K=40, C=0.4, M=1),
                HarmonicLoad((0,), sine=10),
                Cubic((0,), k=2),
                HBConfig(1, 32, method),
            )
            for a, b, c, i in ((6.15, 7.1, 7.2, -1), (7.4, 7.3, 7.25, 1), (7.525, 7.5, 7.475, 1)):
                with self.subTest(method=method, start=a):
                    cfg = FrequencySweep(a, c, probe=b, secant=True, endpoints=True)
                    curve = cfg.solve(p, initial=root(a, i) if i == 1 else None)
                    self.assertIsNone(curve.failure)
                    np.testing.assert_array_equal(curve.values[[0, 1, -1]], [a, b, c])
                    for w, q in zip(curve.values, curve.coefficients, strict=True):
                        np.testing.assert_allclose(q.ravel(), root(w, i), rtol=0, atol=1e-8)
                    if a == 7.525:
                        self.assertGreater(curve.iterations[1, 0], 0)
                    np.testing.assert_allclose(curve.force, 2 * curve.displacement**3, atol=1e-10)

    def test_frequency_scaling_does_not_hide_a_remote_secant_root(self):
        p = oscillator()

        def middle(w):
            d, g = 40 - w**2, 0.4 * w
            y = sorted(np.roots([2.25, 3 * d, d**2 + g**2, -100]))[1]
            return np.array([0, 0, -g * y / 10, (d + 1.5 * y) * y / 10, 0, 0])

        # All three roots have a small residual. A large frequency weight
        # used to accept the high root even when starting on the middle one.
        for a, b in ((7.1, 7.4), (7.525, 7.085)):
            for weight in (0.001, 1, 1000):
                with self.subTest(start=a, weight=weight):
                    scan = FrequencySweep(a, b, probe=b, secant=True, weight_w=weight)
                    points = list(scan.steps(p, initial=middle(a)))
                    self.assertEqual(len(points), 2)
                    w, x, info = points[-1]
                    self.assertEqual(w.item(), b)
                    self.assertLessEqual(info.attempts, 10)
                    np.testing.assert_allclose(x.numpy().ravel(), middle(b), atol=1e-8, rtol=0)
                    self.assertLess(p.equilibrium(x, w, False)[0].abs().max().item(), 2e-8)

        # Even a sweep ending at the probe must validate its weights.
        for weights in (dict(weight_w=-1), dict(weight_w=np.inf), dict(weight=0)):
            scan = FrequencySweep(7.1, 7.4, probe=7.4, secant=True, **weights)
            with self.assertRaisesRegex(ValueError, "weights"):
                list(scan.steps(p, initial=middle(7.1)))

    def test_failed_secant_probe_restores_the_start_and_never_publishes_substeps(self):
        p = oscillator()
        a = 7.525
        d, g = 40 - a**2, 0.4 * a
        y = sorted(np.roots([2.25, 3 * d, d**2 + g**2, -100]))[1]
        seed = np.array([0, 0, -g * y / 10, (d + 1.5 * y) * y / 10, 0, 0])
        # This branch terminates before the requested frequency.
        cfg = FrequencySweep(a, 7.55, probe=7.55, secant=True, max_step=5)
        with self.assertWarnsRegex(RuntimeWarning, "Secant probe failed"):
            curve = cfg.solve(p, initial=seed)
        np.testing.assert_array_equal(curve.values, [a])
        self.assertIn("move the probe closer", curve.failure)
        np.testing.assert_allclose(curve.coefficients[0, 0], seed, atol=1e-9)
        np.testing.assert_allclose(curve.displacement, p.aft.x_time.detach().numpy())
        np.testing.assert_allclose(curve.force, p.aft.f_time.detach().numpy())

        # A different trial actually converges, but on a remote root. A
        # one-attempt budget must reject it without appending it to the curve.
        cfg = FrequencySweep(a, 7.085, probe=7.085, secant=True, max_step=1)
        with self.assertWarnsRegex(RuntimeWarning, "correction exceeded"):
            rejected = cfg.solve(p, initial=seed)
        np.testing.assert_array_equal(rejected.values, [a])
        np.testing.assert_allclose(rejected.displacement, curve.displacement)

    def test_probe_remains_on_upper_duffing_branch(self):
        # H=1: y = A² solves y[(40 - w² + 1.5y)² + (0.4w)²] = 100.
        # The unique initial root continues into the largest of three roots.
        for method in ("analytic", "ad"):
            p = HarmonicBalance(
                Model(K=40, C=0.4, M=1),
                HarmonicLoad((0,), sine=10),
                Cubic((0,), k=2),
                HBConfig(1, 32, method),
            )
            sweep = FrequencySweep(6.7, 7.2, probe=7.1, secant=True, endpoints=True)
            curve = sweep.solve(p)
            self.assertIsNone(curve.failure)
            np.testing.assert_allclose(curve.values[[0, 1, -1]], [6.7, 7.1, 7.2])
            for w, q in zip(curve.values, curve.coefficients, strict=True):
                d = 40 - w**2
                roots = np.roots([2.25, 3 * d, d**2 + (0.4 * w) ** 2, -100])
                upper = max(y.real for y in roots if abs(y.imag) < 1e-10)
                self.assertAlmostEqual(np.linalg.norm(q[0, 2:4]) ** 2, upper, places=8)
            warm = sweep.solve(p, initial=curve.coefficients[0])
            np.testing.assert_allclose(curve.coefficients, warm.coefficients, atol=1e-10)

    def test_both_probes_reuse_the_converged_start(self):
        p = oscillator()
        for sweep, target, expected in (
            (FrequencySweep(6.725, 7.2, endpoints=True), 7.2, 3.0016330331),
            (ParameterSweep("k", 6.725, 2, 1.95, 1.8, endpoints=True), 1.8, 2.4717059131),
        ):
            with self.subTest(sweep=sweep):
                curve = sweep.solve(p)
                self.assertIsNone(curve.failure)
                self.assertEqual(curve.values[-1], target)
                self.assertAlmostEqual(
                    np.linalg.norm(curve.coefficients[-1, 0, 2:4]), expected, places=8
                )
                self.assertEqual(p.fn.k, 2)

    def test_frequency_seeds_and_endpoint_inherit_tolerance(self):
        for method in ("ad", "analytic"):
            config = FrequencySweep(5.1, 5.85, arc_len=0.12, endpoints=True, max_err=1e-12)
            steps = list(config.steps(oscillator(method)))
            self.assertEqual(steps[-1][0].item(), config.stop)
            self.assertLessEqual(max(s.scaled_residual for _, _, s in steps), config.max_err)
        probe = FrequencySweep(4.2, 4.0, probe=4.1, secant=True, max_err=1e-12)
        first, second, *_ = probe.steps(oscillator())
        self.assertLessEqual(max(first[-1].scaled_residual, second[-1].scaled_residual), 1e-12)

    def test_bracketed_endpoints_stay_on_the_local_duffing_branch(self):
        # H=1 independently identifies all three periodic responses. A
        # successful Newton solve can also select one of the other roots.
        def root(w, k, index):
            d, g, c = 40 - w**2, 0.4 * w, 0.75 * k
            roots = np.roots([c**2, 2 * d * c, d**2 + g**2, -100])
            self.assertTrue(np.all(np.isreal(roots)) and min(roots) > 0)
            y = sorted(roots)[index]
            return [0, 0, -g * y / 10, (d + c * y) * y / 10]

        for method in ("analytic", "ad"):
            p = HarmonicBalance(
                Model(K=40, C=0.4, M=1),
                HarmonicLoad((0,), sine=10),
                Cubic((0,), k=2),
                HBConfig(1, 32, method),
            )
            for start, stop, ds, index in (
                (7.1, 7.09, 0.7, 0),
                (7.4, 7.41, 0.5, 1),
                (7.2, 7.44, 1.5, 2),
            ):
                initial = np.array(root(start, 2, index)) if index else None
                with self.subTest(method=method, stop=stop):
                    cfg = FrequencySweep(start, stop, arc_len=ds, endpoints=True)
                    result = cfg.solve(p, initial=initial)
                    self.assertIsNone(result.failure)
                    self.assertEqual(result.values[-1], stop)
                    np.testing.assert_allclose(
                        result.coefficients[-1].ravel(), root(stop, 2, index), atol=1e-8, rtol=0
                    )
            # Even a converged chord seed can select the middle root when
            # the whole bracket is on the upper branch. Test saved sections too.
            upper = FrequencySweep(7.2, 7.5207, arc_len=1.5, endpoints=True)
            curve = upper.solve(p, initial=np.array(root(7.2, 2, 2)))
            for w in (7.42, 7.43, 7.44):
                (q,) = curve.crossings(p, w)
                np.testing.assert_allclose(q.numpy().ravel(), root(w, 2, 2), atol=1e-8, rtol=0)
            with self.subTest(method=method, parameter="k"):
                result = ParameterSweep("k", 7.2, 2.6, 2.77, 3.67, endpoints=True).solve(p)
                self.assertIsNone(result.failure)
                self.assertEqual(result.values[-1], 3.67)
                np.testing.assert_allclose(
                    result.coefficients[-1].ravel(), root(7.2, 3.67, 0), atol=1e-8, rtol=0
                )
                self.assertEqual(p.fn.k, 2)

    def test_endpoint_chord_first_then_nearer_state_and_failed_status(self):
        solver = NewtonSolver(oscillator(), max_iter=0, max_err=1e-12)
        w = solver.balance.scalar(4.0)
        q = NewtonSolver(solver.balance).solve_w_X(w)
        left = w + 3, q + 3
        right = w - 1, q - 1
        x, info = _endpoint(solver, w, w, left, right)
        torch.testing.assert_close(x, q)
        self.assertEqual((info.attempts, info.section), (1, "endpoint-chord"))
        # With zero iterations only an already exact seed can succeed.
        for before, after in (((w + 3, q + 3), (w - 1, q)), ((w - 1, q), (w + 3, q + 3))):
            x, info = _endpoint(solver, w, w, before, after)
            torch.testing.assert_close(x, q)
            self.assertEqual((info.attempts, info.section), (2, "endpoint-nearest"))
        with self.assertRaisesRegex(SolverError, "nearest-state retry") as error:
            _endpoint(solver, w, w, (w + 3, q + 4), right)
        self.assertEqual(error.exception.info.attempts, 2)
        with self.assertRaises(SolverError) as error:
            _endpoint(solver, w, w + 5, left, right)
        self.assertEqual(error.exception.info.attempts, 1)

    def test_remote_roots_do_not_count_as_local_corrections(self):
        solver = NewtonSolver(oscillator())
        w = solver.balance.scalar(4)
        q = solver.solve_w_X(w)
        # Simulate two converged corrections that both left the local arc.
        with patch.object(solver, "solve_w_X", return_value=q + 8):
            with self.assertRaisesRegex(SolverError, "local chord") as failure:
                _endpoint(solver, w, w, (w - 1, q), (w + 1, q + 1))
        self.assertFalse(failure.exception.info.converged)
        self.assertEqual(failure.exception.info.attempts, 2)

    def test_warm_start_corrects_both_seeds(self):
        problem = oscillator()
        initial = NewtonSolver(problem).solve_w_X(3.9)
        sweep = FrequencySweep(4.0, 4.2, probe=4.05, endpoints=True, secant=True)
        with patch.object(NewtonSolver, "_linear_seed", side_effect=AssertionError("cold start")):
            curve = sweep.solve(problem, initial=initial)
        np.testing.assert_allclose(curve.values[[0, 1, -1]], [4.0, 4.05, 4.2])

    def test_short_frequency_branch_agrees_across_derivatives(self):
        def solve(method):
            curve = FrequencySweep(start=4, stop=4.24, arc_len=0.1, endpoints=True).solve(
                oscillator(method)
            )
            self.assertIsNone(curve.failure)
            self.assertGreater(len(curve.values), 2)
            self.assertEqual(curve.values[-1], 4.24)
            return curve

        ad, analytic = solve("ad"), solve("analytic")
        np.testing.assert_allclose(ad.values, analytic.values, atol=1e-12)
        np.testing.assert_allclose(ad.coefficients, analytic.coefficients, atol=1e-12)

    def test_probe_estimates_step_but_secant_keeps_both_seeds(self):
        probe = FrequencySweep(start=4, probe=4.1, stop=3.74).solve(oscillator())
        self.assertTrue(np.all(probe.values < 4))
        self.assertLessEqual(probe.values[-1], 3.74)

        curve = FrequencySweep(start=4, probe=3.9, stop=3.74, secant=True, endpoints=True).solve(
            oscillator()
        )
        np.testing.assert_array_equal(curve.values[[0, 1, -1]], [4, 3.9, 3.74])
        self.assertTrue(np.all(np.diff(curve.values) < 0))
        expected = NewtonSolver(oscillator()).solve_w_X(3.74)
        np.testing.assert_allclose(curve.coefficients[-1], expected.numpy(), atol=1e-9)

    def test_history_follows_active_dofs_while_coefficients_keep_global_order(self):
        model = Model(M=[[1, 0], [0, 1]], C=[[0.4, 0], [0, 0.4]], K=[[40, 0], [0, 80]])
        load = HarmonicLoad((0, 1), sine=(10, 20))
        force = Cubic((1, 0), k=2)
        problem = HarmonicBalance(
            model, load, force, HBConfig(harmonics=2, samples=32, derivatives="analytic")
        )
        curve = FrequencySweep(
            start=4, probe=3.9, stop=3.74, secant=True, endpoints=True, keep_history=True
        ).solve(problem)
        data = mat_contents(curve)
        count = len(curve.values)
        np.testing.assert_array_equal(data["w"], curve.values[:, None])
        self.assertEqual(data["X"].shape, (count, 1, 12))
        self.assertEqual(data["x"].shape, (count, 2, 32))
        for coefficients, history in zip(data["X"], data["x"], strict=True):
            global_x = problem.aft.freq_time(torch.from_numpy(coefficients))
            np.testing.assert_allclose(history, global_x[[1, 0]].numpy(), atol=1e-12)
        np.testing.assert_allclose(curve.amplitude, abs(data["x"]).max(axis=2))
        np.testing.assert_allclose(curve.force, 2 * data["x"][-1] ** 3, atol=1e-12)

    def test_point_limit_preserves_only_accepted_points(self):
        with self.assertWarnsRegex(RuntimeWarning, "延拓停止"):
            curve = FrequencySweep(4, stop=5, arc_len=0.1, max_points=2).solve(oscillator())
        self.assertEqual(len(curve.values), 2)
        self.assertLess(curve.values[-1], 5)
        self.assertTrue(curve.failure)
        with self.assertRaises(SweepLimit):
            FrequencySweep(4, stop=5, arc_len=0.1, max_points=0).solve(oscillator())

    def test_parameter_sweep_exports_named_coordinate_without_history(self):
        curve = ParameterSweep("k", frequency=4, start=2, probe=2.1, stop=2.23).solve(oscillator())
        self.assertIsNone(curve.failure)
        self.assertGreaterEqual(curve.values[-1], 2.23)
        self.assertTrue(np.all(np.diff(curve.values) > 0))
        self.assertTrue(np.all(np.diff(curve.amplitude[:, 0]) < 0))
        data = mat_contents(curve)
        np.testing.assert_array_equal(data["k"], curve.values[:, None])
        self.assertEqual(data["X"].shape, (len(curve.values), 1, 6))
        self.assertNotIn("w", data)
        self.assertNotIn("x", data)

    def test_event_gap_records_projected_mean_and_sampled_maximum(self):
        model = Model(K=40, C=0.4, M=1)
        load = HarmonicLoad((0,), sine=10)
        force = Gap((0,), g=0.2, k=4, integration="event")
        problem = HarmonicBalance(
            model, load, force, HBConfig(harmonics=2, samples=8, derivatives="analytic")
        )
        rows, _ = gap_records(problem, start=4, stop=4.01, arc_len=0.05)
        last, aft = rows[-1], problem.aft
        self.assertEqual(last["omega_rad_s"], 4.01)
        self.assertAlmostEqual(last["sampled_peak_normal_force"], aft.f_time.max().item())
        self.assertAlmostEqual(last["mean_normal_force"], aft.get_vector()[0, 0].item())
        self.assertNotAlmostEqual(last["mean_normal_force"], aft.f_time.mean().item())

    def test_headless_peak_demo_profiles_the_seed_only(self):
        argv = [
            "demo",
            "06",
            "--max-stiffness",
            "1",
            "--derivatives",
            "analytic",
            "--no-show",
            "--profile",
        ]
        with (
            TemporaryDirectory() as output_dir,
            patch("sys.argv", [*argv, "--output", output_dir]),
            patch("nhp.tools.Display.show") as show,
            redirect_stdout(StringIO()) as output,
        ):
            main()
            self.assertEqual(
                {p.name for p in Path(output_dir).iterdir()},
                {"peaks.csv", "frequency_response.csv", "resonance.png"},
            )
        show.assert_not_called()
        self.assertIn("solver.peak", output.getvalue())
        self.assertIn("aft.project_force", output.getvalue())

    def test_peaks_only_exports_seed_points_without_sweeping(self):
        for number, limit, end, seeds in (
            ("06", "--max-stiffness", "1", [1.0]),
            ("11", "--max-preload", "20", [10.0, 20.0]),
        ):
            argv = ["demo", number, limit, end, "--peaks-only", "--derivatives", "analytic"]
            with (
                self.subTest(number=number),
                TemporaryDirectory() as folder,
                patch("sys.argv", [*argv, "--output", folder]),
                patch("nhp.analysis.resonance.resonance_response") as sweep,
                patch("nhp.tools.Display.show") as show,
                redirect_stdout(StringIO()),
            ):
                main()
                sweep.assert_not_called()
                show.assert_not_called()
                self.assertEqual([p.name for p in Path(folder).iterdir()], ["peaks.csv"])
                params = np.loadtxt(
                    Path(folder) / "peaks.csv", delimiter=",", skiprows=1, usecols=0
                )
                np.testing.assert_array_equal(np.atleast_1d(params), seeds)
