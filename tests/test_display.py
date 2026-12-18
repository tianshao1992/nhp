import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from nhp.analysis.resonance import ResonanceResponse, ResonanceSweep
from nhp.tools.Display import Panel, PlotResults, plot_panels, plot_resonance


class PlotResultsTests(unittest.TestCase):
    def test_saved_resonance_preserves_fold_order(self):
        from nhp.tools.Results import save_resonance

        history = torch.zeros(4)
        branch = ResonanceSweep(
            20.0, (4.0, 6.0, 5.0), (1.0, 2.0, 3.0), (5.0, 3.0), history, history
        )
        response = ResonanceResponse((branch,), ((20.0, 5.0, 3.0),), (4.0, 6.0))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "results" / "frequency_response.csv"
            save_resonance(response, path, "n0")
            values = np.loadtxt(path, skiprows=1, delimiter=",")
            np.testing.assert_array_equal(values[:, 1], branch.frequency)
            np.testing.assert_array_equal(values[:, 2], branch.amplitude)

    def setUp(self):
        self.enterContext(patch("nhp.tools.Display.plt.subplots", side_effect=self.agg_subplots))
        self.enterContext(
            patch("nhp.tools.Display.plt.subplot_mosaic", side_effect=self.agg_mosaic)
        )
        for method in ("show", "pause"):
            self.enterContext(
                patch(f"nhp.tools.Display.plt.{method}", side_effect=AssertionError(method))
            )
        self.plotter = PlotResults(Nf=2, Nh=2)

    @staticmethod
    def agg_subplots(
        nrows=1,
        ncols=1,
        *,
        sharex=False,
        sharey=False,
        num=None,
        clear=False,
        figsize=None,
        layout=None,
        squeeze=True,
    ):
        figure = Figure(figsize=figsize, layout=layout)
        FigureCanvasAgg(figure)
        return figure, figure.subplots(nrows, ncols, sharex=sharex, sharey=sharey, squeeze=squeeze)

    @staticmethod
    def agg_mosaic(mosaic, *, figsize, layout, width_ratios):
        figure = Figure(figsize=figsize, layout=layout)
        FigureCanvasAgg(figure)
        return figure, figure.subplot_mosaic(mosaic, width_ratios=width_ratios)

    def test_curves_preserve_fold_order_and_use_exact_peak_marker(self):
        figure, axis = self.agg_subplots()
        omega = [torch.tensor([3.0]), 5.0, torch.tensor(4.0), 6.0]
        amplitude = torch.tensor([[1.0], [2.0], [3.0], [2.0]], requires_grad=True)
        marker = (4.125, 3.01)
        result = self.plotter.curves(
            [(omega, amplitude, "Case A"), (omega, [2.0, 2.1, 2.2, 2.3], "Case B")],
            axis=axis,
            xlabel="Frequency",
            ylabel="Amplitude",
            peaks=[marker, None],
            locus=([4.125, 4.3], [3.01, 3.08]),
        )
        self.assertIs(result, axis)
        first, second, locus, peak = axis.lines
        np.testing.assert_array_equal(first.get_xdata(), [3.0, 5.0, 4.0, 6.0])
        np.testing.assert_array_equal(first.get_ydata(), [1.0, 2.0, 3.0, 2.0])
        self.assertEqual(second.get_label(), "Case B")
        self.assertEqual(locus.get_linestyle(), "--")
        self.assertEqual(peak.get_marker(), "o")
        self.assertEqual(peak.get_color(), first.get_color())
        np.testing.assert_array_equal(peak.get_xdata(), [marker[0]])
        np.testing.assert_array_equal(peak.get_ydata(), [marker[1]])
        figure.canvas.draw()

    def test_phaseplot_builds_only_needed_panels_and_can_overlay(self):
        xs = [np.arange(3), np.arange(4), np.arange(5), np.arange(6)]
        forces = [torch.as_tensor(-x) for x in xs]
        names = ("A", "B", "C", "D")
        figure = self.plotter.phaseplot(xs, forces, True, names=names, fig_size=(9, 6))
        self.assertIsInstance(figure.canvas, FigureCanvasAgg)
        self.assertEqual([axis.get_title() for axis in figure.axes], list(names))
        for axis, x, force in zip(figure.axes, xs, forces):
            self.assertEqual(len(axis.lines), 1)
            np.testing.assert_array_equal(axis.lines[0].get_xdata(), x)
            np.testing.assert_array_equal(axis.lines[0].get_ydata(), force.numpy())
        self.assertEqual(figure.axes[-1].get_subplotspec().rowspan.start, 1)
        figure.canvas.draw()

        _, overlay = self.agg_subplots()
        self.assertIs(self.plotter.phaseplot(xs[:2], forces[:2], axis=overlay), overlay)
        self.assertEqual([line.get_label() for line in overlay.lines], ["DOF 1", "DOF 2"])
        self.assertIsNone(self.plotter.phaseplot([], []))

    def test_frequency_histories_accept_single_and_multiple_curves(self):
        omega = torch.tensor([[1.0], [2.0], [1.5]])
        displacement = torch.tensor([0.2, 0.4, 0.8])
        axis = self.plotter.displacement(omega, displacement, "Response", True)
        self.assertEqual([line.get_label() for line in axis.lines], ["Response"])
        np.testing.assert_array_equal(axis.lines[0].get_xdata(), [1.0, 2.0, 1.5])

        result = self.plotter.sensitivity(omega, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], axis=axis)
        self.assertIs(result, axis)
        self.assertEqual([line.get_label() for line in axis.lines], ["Response", "DOF 1", "DOF 2"])
        self.assertEqual(axis.get_ylabel(), "Sensitivity")

    def test_iteration_and_harmonic_histories_keep_their_layout(self):
        frequencies = [2.0, 3.0]
        iterations = torch.tensor([[[1, 4]], [[2, 3]]])
        counts = self.plotter.iterations(frequencies, iterations)
        self.assertEqual([line.get_label() for line in counts.lines], ["Step", "Iteration"])
        np.testing.assert_array_equal(counts.lines[1].get_ydata(), [4, 3])

        states = torch.tensor(
            [
                [[1.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0]],
                [[2.0, 3.0, 0.0, 0.0, 0.0, 5.0, 0.0, 12.0]],
            ]
        )
        coefficients = self.plotter.harmonics(frequencies, states, DOFs=(1,))
        self.assertEqual(
            [line.get_label() for line in coefficients.lines], ["DOF 2, H0", "DOF 2, H1"]
        )
        np.testing.assert_array_equal(coefficients.lines[0].get_ydata(), [2.0, 3.0])
        np.testing.assert_array_equal(coefficients.lines[1].get_ydata(), [5.0, 13.0])

    def test_stability_accepts_a_single_frequency_and_preserves_modes(self):
        figure = self.plotter.stability([7.0], [[-0.2, 1.0], [0.03, -1.0]], eig_num=2)
        self.assertEqual(len(figure.axes), 2)
        real, imaginary = figure.axes
        np.testing.assert_allclose(real.collections[0].get_offsets(), [[7.0, -0.2]])
        np.testing.assert_allclose(real.collections[1].get_offsets(), [[7.0, 0.03]])
        np.testing.assert_allclose(imaginary.collections[1].get_offsets(), [[7.0, -1.0]])
        np.testing.assert_array_equal(real.lines[0].get_ydata(), [0, 0])
        figure.canvas.draw()

    def test_mismatched_coordinates_or_labels_fail_clearly(self):
        _, axis = self.agg_subplots()
        with self.assertRaisesRegex(ValueError, "same number"):
            self.plotter.curves([([1.0], [2.0, 3.0], "Bad")], axis=axis, xlabel="x", ylabel="y")
        self.assertEqual(len(axis.lines), 0)
        with self.assertRaisesRegex(ValueError, "one label per curve"):
            self.plotter.displacement(
                [1.0, 2.0], [[3.0, 4.0], [5.0, 6.0]], names=["Only one"], axis=axis
            )

    def test_panels_export_curves_with_scales_and_titles(self):
        panel = Panel(
            [([1.0, 2.0], [3.0, 4.0], "Case")],
            "ω",
            "Amplitude",
            title="Frequency response",
            xscale="log",
            xlim=(0.5, 3.0),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "response.svg"
            figure = plot_panels([panel], path=path, close=True)
            self.assertIn("<svg", path.read_text(encoding="utf-8"))
        (axis,) = figure.axes
        self.assertEqual(axis.get_xscale(), "log")
        self.assertEqual(axis.get_xlim(), (0.5, 3.0))
        self.assertEqual(axis.get_title(), "Frequency response")

    def test_resonance_consumes_completed_branches_in_both_layouts(self):
        case = ResonanceSweep(
            10.0,
            (4.0, 6.0, 5.0),
            (1.0, 3.0, 2.0),
            (6.0, 3.0),
            torch.tensor([-1.0, 1.0]),
            torch.tensor([0.0, 2.0]),
        )
        response = ResonanceResponse((case,), ((10.0, 6.0, 3.0), (20.0, 7.0, 2.0)), (3.0, 8.0))

        gap = plot_resonance(response, "k", force_label="Contact force")
        frequency, contact = gap.axes
        np.testing.assert_array_equal(frequency.lines[0].get_xdata(), case.frequency)
        np.testing.assert_array_equal(frequency.lines[-1].get_xdata(), [6.0])
        self.assertEqual(frequency.get_xlim(), (3.0, 8.0))
        self.assertEqual(contact.get_ylabel(), "Contact force")

        friction = plot_resonance(
            response,
            "n0",
            force_label="Tangential force",
            parameter_label="Normal preload",
            optimum=(20.0, 2.0),
        )
        _, preload, tangent = friction.axes
        self.assertEqual(preload.get_xlabel(), "Normal preload")
        np.testing.assert_array_equal(preload.lines[-1].get_xdata(), [20.0])
        self.assertEqual(tangent.get_ylabel(), "Tangential force")


if __name__ == "__main__":
    unittest.main()
