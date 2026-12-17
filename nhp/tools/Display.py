"""Batch plots for harmonic-balance responses and continuation diagnostics."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

FREQUENCY = "Excitation frequency (rad/s)"


@dataclass(frozen=True)
class Panel:
    """Curves and axes for one panel. Each curve is (x, y, label)."""

    curves: Iterable[tuple]
    xlabel: str
    ylabel: str
    title: str | None = None
    xscale: str = "linear"
    yscale: str = "linear"
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    peaks: Iterable[tuple | None] = ()
    locus: tuple | None = None


def _numeric(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else value


def _array(values):
    if isinstance(values, (list, tuple)):
        return np.asarray([_numeric(item) for item in values])
    return np.asarray(_numeric(values))


def _vector(values):
    if isinstance(values, (list, tuple)) and any(hasattr(item, "detach") for item in values):
        return np.concatenate([_array(item).reshape(-1) for item in values])
    return _array(values).reshape(-1)


def _coordinates(x, y):
    x, y = _vector(x), _vector(y)
    if x.size != y.size:
        raise ValueError("x and y must contain the same number of points")
    return x, y


def _histories(values):
    """Normalize a single vector or a collection of curve-major histories."""
    if isinstance(values, (tuple, list)):
        if values and all(np.isscalar(item) or getattr(item, "ndim", None) == 0 for item in values):
            return (values,)
        return values
    values = _array(values)
    return (values,) if values.ndim <= 1 else values


def _labels(names, count):
    if names is None:
        return [f"DOF {index + 1}" for index in range(count)]
    names = (names,) if isinstance(names, str) else tuple(names)
    if len(names) != count:
        raise ValueError("provide one label per curve")
    return names


def _axis(axis, fig_size, fig_channel):
    if axis is not None:
        return axis
    if fig_channel is not None and plt.fignum_exists(fig_channel):
        figure = plt.figure(fig_channel)
        if fig_size is not None:
            figure.set_size_inches(*fig_size)
        return figure.gca()
    size = (8, 4.5) if fig_size is None else fig_size
    _, axis = plt.subplots(num=fig_channel, figsize=size, layout="constrained")
    return axis


def _style(axis, xlabel, ylabel, title=None, *, legend=True):
    axis.set(xlabel=xlabel, ylabel=ylabel)
    if title is not None:
        axis.set_title(title)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=0.22)
    axis.set_axisbelow(True)
    if legend and axis.get_legend_handles_labels()[0]:
        axis.legend()


class PlotResults:
    """Draw completed histories. The caller controls display and saving."""

    def __init__(self, Nf, Nh):
        self.Nf = Nf
        self.Nh = Nh

    @staticmethod
    def curves(
        curves,
        *,
        xlabel,
        ylabel,
        axis=None,
        fig_size=None,
        fig_channel=None,
        title=None,
        peaks=(),
        locus=None,
    ):
        """Draw (x, y, label) curves in the supplied order and return their axis.

        Each entry in peaks gives the exact (x, y) marker for its curve.
        Use None to omit an individual marker. Locus, when supplied, is a
        pair of vectors drawn independently of the fixed-parameter curves.
        """
        data = [(*_coordinates(x, y), label) for x, y, label in curves]
        markers = [None if point is None else _coordinates(*point) for point in peaks]
        peak_locus = None if locus is None else _coordinates(*locus)
        axis = _axis(axis, fig_size, fig_channel)
        lines = [axis.plot(x, y, label=label)[0] for x, y, label in data]
        if peak_locus is not None:
            axis.plot(*peak_locus, "k--", linewidth=1, label="Resonance peak locus")
        for line, marker in zip(lines, markers):
            if marker is not None:
                axis.plot(*marker, "o", color=line.get_color(), zorder=3)
        _style(axis, xlabel, ylabel, title)
        return axis

    @classmethod
    def displacement(
        cls,
        ws,
        Qs,
        names=None,
        if_pause=False,
        *,
        fig_size=None,
        fig_channel=None,
        axis=None,
        xlabel=FREQUENCY,
    ):
        return cls._frequency_curves(
            ws, Qs, names, xlabel, "Displacement amplitude", axis, fig_size, fig_channel
        )

    def sensitivity(
        self, ws, Ss, if_pause=False, *, names=None, axis=None, fig_size=None, fig_channel=None
    ):
        return self._frequency_curves(
            ws, Ss, names, FREQUENCY, "Sensitivity", axis, fig_size, fig_channel
        )

    @classmethod
    def _frequency_curves(cls, ws, histories, names, xlabel, ylabel, axis, fig_size, fig_channel):
        frequencies = _vector(ws)
        histories = _histories(histories)
        curves = (
            (frequencies, values, name)
            for values, name in zip(histories, _labels(names, len(histories)))
        )
        return cls.curves(
            curves,
            xlabel=xlabel,
            ylabel=ylabel,
            axis=axis,
            fig_size=fig_size,
            fig_channel=fig_channel,
        )

    @classmethod
    def iterations(cls, ws, Its, if_pause=False, *, axis=None, fig_size=None, fig_channel=None):
        frequencies = _vector(ws)
        values = np.atleast_1d(_array(Its))
        if values.shape[0] != frequencies.size:
            raise ValueError("provide one row of iteration counts per frequency")
        values = values.reshape(len(values), int(np.prod(values.shape[1:])))
        names = (
            ("Step", "Iteration")
            if values.shape[1] == 2
            else [f"Iteration {i + 1}" for i in range(values.shape[1])]
        )
        curves = ((frequencies, values[:, i], name) for i, name in enumerate(names))
        return cls.curves(
            curves,
            xlabel=FREQUENCY,
            ylabel="Count",
            axis=axis,
            fig_size=fig_size,
            fig_channel=fig_channel,
        )

    def phaseplot(
        self, xs, fs, if_pause=False, *, names=None, axis=None, fig_size=None, fig_channel=None
    ):
        """Draw one force–displacement panel per DOF, or overlay on axis."""
        xs, fs = _histories(xs), _histories(fs)
        count = len(xs)
        if count != len(fs):
            raise ValueError("provide one force history per displacement history")
        curves = zip(xs, fs, _labels(names, count))
        if axis is not None:
            return self.curves(curves, xlabel="Displacement", ylabel="Force", axis=axis)
        if not count:
            return None
        data = [(*_coordinates(x, force), name) for x, force, name in curves]
        columns = min(3, count)
        rows = (count + columns - 1) // columns
        size = (4 * columns, 3.4 * rows) if fig_size is None else fig_size
        figure, axes = plt.subplots(
            rows,
            columns,
            num=fig_channel,
            clear=True,
            figsize=size,
            layout="constrained",
            squeeze=False,
        )
        for panel, (x, force, name) in zip(axes.flat, data):
            panel.plot(x, force)
            _style(panel, "Displacement", "Force", name)
        for panel in list(axes.flat)[count:]:
            panel.remove()
        return figure

    def harmonics(
        self, ws, Xs, DOFs=(0,), if_pause=False, *, axis=None, fig_size=None, fig_channel=None
    ):
        frequencies = _vector(ws)
        pairs = _array(Xs).reshape(-1, self.Nh, 2, self.Nf)
        amplitudes = np.linalg.norm(pairs, axis=2)
        curves = (
            (frequencies, amplitudes[:, order, dof], f"DOF {dof + 1}, H{order}")
            for dof in DOFs
            for order in range(self.Nh)
        )
        return self.curves(
            curves,
            xlabel=FREQUENCY,
            ylabel="Harmonic amplitude",
            axis=axis,
            fig_size=fig_size,
            fig_channel=fig_channel,
        )

    def stability(self, ws, Ls, eig_num=2, if_pause=False, *, fig_size=None, fig_channel=None):
        frequencies = _vector(ws)
        if not frequencies.size:
            return None
        exponents = _array(Ls)
        if not exponents.ndim or exponents.shape[-1] != 2:
            raise ValueError("provide real and imaginary parts for each exponent")
        if frequencies.size == 1 and exponents.ndim < 3:
            exponents = exponents.reshape(1, -1, 2)
        if exponents.shape[0] != frequencies.size:
            raise ValueError("provide one set of exponents per frequency")
        exponents = exponents.reshape(frequencies.size, -1, 2)
        size = (8, 5.5) if fig_size is None else fig_size
        figure, axes = plt.subplots(
            2, 1, sharex=True, num=fig_channel, clear=True, figsize=size, layout="constrained"
        )
        for axis, values, ylabel in zip(
            axes,
            (exponents[..., 0], exponents[..., 1]),
            (r"$\mathrm{Re}(\lambda)$", r"$\mathrm{Im}(\lambda)$"),
        ):
            for mode in range(min(eig_num, values.shape[1])):
                axis.scatter(frequencies, values[:, mode], s=8)
            _style(axis, "", ylabel)
        axes[0].axhline(0, color="0.4", linewidth=1, linestyle="--")
        axes[-1].set_xlabel(FREQUENCY)
        return figure


def _draw_panel(axis, panel):
    axis.set(xscale=panel.xscale, yscale=panel.yscale)
    PlotResults.curves(
        panel.curves,
        axis=axis,
        xlabel=panel.xlabel,
        ylabel=panel.ylabel,
        title=panel.title,
        peaks=panel.peaks,
        locus=panel.locus,
    )
    if panel.xlim is not None:
        axis.set_xlim(panel.xlim)
    if panel.ylim is not None:
        axis.set_ylim(panel.ylim)


def show():
    """Show figures created by the completed calculations."""
    plt.show()


def _finish(figure, *, path=None, dpi=None, show=False, close=False):
    if path is not None:
        if isinstance(path, (str, Path)):
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=dpi)
    if show:
        plt.show()
    if close:
        plt.close(figure)
    return figure


def plot_panels(
    panels,
    *,
    columns=1,
    sharex=False,
    sharey=False,
    path=None,
    dpi=None,
    show=False,
    close=False,
    fig_size=None,
):
    """Draw completed curves with optional export and display."""
    panels = tuple(panels)
    if not panels or columns < 1:
        raise ValueError("provide at least one panel and one column")
    columns = min(columns, len(panels))
    rows = ceil(len(panels) / columns)
    size = (7 * columns, 4.5 * rows) if fig_size is None else fig_size
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=size,
        squeeze=False,
        layout="constrained",
        sharex=sharex,
        sharey=sharey,
    )
    for axis, panel in zip(axes.flat, panels):
        _draw_panel(axis, panel)
    for axis in list(axes.flat)[len(panels) :]:
        axis.remove()
    return _finish(figure, path=path, dpi=dpi, show=show, close=close)


def plot_convergence(
    frequencies, amplitudes, iterations, *, path, xscale="linear", xlim=None, ylim=None, show=False
):
    """Draw a response and the recorded continuation and Newton iterations."""
    figure, (response, counts) = plt.subplots(2, 1, figsize=(12, 8), layout="constrained")
    PlotResults.displacement(frequencies, amplitudes, axis=response)
    response.set(
        xscale=xscale,
        yscale="log",
        xlim=xlim,
        ylim=ylim,
        ylabel="Sampled peak absolute displacement",
    )
    PlotResults.iterations(frequencies, iterations, axis=counts)
    counts.set(xscale=xscale, xlim=xlim)
    return _finish(figure, path=path, show=show, close=True)


def plot_resonance(
    response,
    parameter_name,
    *,
    force_label,
    parameter_label=None,
    optimum=None,
    path=None,
    close=False,
):
    """Draw completed frequency branches, a resonance locus and contact loops."""
    cases = response.sweeps
    parameters, frequency, amplitude = zip(*response.locus)
    labels = [f"{parameter_name} = {case.parameter:.4g}" for case in cases]
    amplitude_label = (
        "First-harmonic amplitude"
        if response.harmonic == 1
        else f"Harmonic {response.harmonic} amplitude"
    )
    frequency_panel = Panel(
        [(case.frequency, case.amplitude, label) for case, label in zip(cases, labels)],
        FREQUENCY,
        amplitude_label,
        xlim=response.frequency_limits,
        peaks=[case.peak for case in cases],
        locus=(frequency, amplitude),
    )
    contact_panel = Panel(
        [(case.displacement, case.force, label) for case, label in zip(cases, labels)],
        "Displacement",
        force_label,
    )
    if parameter_label is None:
        layout = [["response", "contact"]]
        size = (12, 4.5)
    else:
        layout = [["response", "parameter"], ["response", "contact"]]
        size = (12, 6.5)
    figure, axes = plt.subplot_mosaic(
        layout, figsize=size, layout="constrained", width_ratios=(1.35, 1)
    )
    _draw_panel(axes["response"], frequency_panel)
    _draw_panel(axes["contact"], contact_panel)
    if parameter_label is not None:
        markers = () if optimum is None else (optimum,)
        _draw_panel(
            axes["parameter"],
            Panel(
                [(parameters, amplitude, None)],
                parameter_label,
                f"Resonant {amplitude_label.lower()}",
                peaks=markers,
            ),
        )
    return _finish(figure, path=path, close=close)


def plot_backend_overlay(panels, *, path):
    """Overlay matched output panels while preserving both continuation orders."""
    columns = min(2, len(panels))
    rows = ceil(len(panels) / columns)
    fig, axes = plt.subplots(
        rows, columns, squeeze=False, layout="constrained", figsize=(7 * columns, 4.5 * rows)
    )
    for axis, (metadata, curves, markers) in zip(axes.flat, panels):
        axis.set(xscale=metadata["xscale"], yscale=metadata["yscale"])
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        by_label = {}
        for (x, y, label, backend), marker in zip(curves, markers):
            has_marker = marker not in (None, "", "None", " ")
            color = (
                "0.2"
                if has_marker
                else colors[by_label.setdefault(label, len(by_label)) % len(colors)]
            )
            linestyle = "None" if has_marker else ("-" if backend == "ad" else "--")
            axis.plot(
                x,
                y,
                linestyle=linestyle,
                marker=marker,
                color=color,
                markerfacecolor="none" if backend == "analytic" else color,
                linewidth=1.3,
                markersize=5,
                label=label if backend == "ad" and not has_marker else None,
            )
        _style(axis, metadata["xlabel"], metadata["ylabel"], metadata["title"], legend=False)
        handles, names = axis.get_legend_handles_labels()
        axis.legend(
            [*handles, Line2D([], [], color="0.2"), Line2D([], [], color="0.2", linestyle="--")],
            [*names, "ad", "analytic"],
            fontsize="small",
            ncols=2 if len(names) > 4 else 1,
        )
    for axis in list(axes.flat)[len(panels) :]:
        axis.remove()
    return _finish(fig, path=path, dpi=135, close=True)


def plot_backend_times(results, *, path):
    """Plot solver and demo wall times, marking any incomplete runs."""
    demos = list(dict.fromkeys(row["demo"] for row in results))
    positions = {name: index for index, name in enumerate(demos)}
    fig, axes = plt.subplots(
        1, 2, sharey=True, figsize=(12, max(3.0, len(demos) * 0.45)), layout="constrained"
    )
    for axis, metric, label in zip(
        axes,
        ("solver_seconds", "demo_seconds"),
        ("Newton and arclength time (s)", "Full demo time (s)"),
    ):
        for backend, offset, color, marker in (
            ("ad", -0.12, "#2166ac", "o"),
            ("analytic", 0.12, "#b35806", "s"),
        ):
            subset = [
                row for row in results if row["backend"] == backend and (row[metric] or 0) > 0
            ]
            if subset:
                time = [row[metric] for row in subset]
                where = [positions[row["demo"]] + offset for row in subset]
                face = [color if row["status"] == "complete" else "none" for row in subset]
                axis.scatter(
                    time, where, edgecolors=color, facecolors=face, marker=marker, label=backend
                )
        runnable = {row["demo"] for row in results if (row[metric] or 0) > 0}
        for name in demos:
            if name not in runnable:
                axis.text(
                    0.035,
                    positions[name],
                    "No timing",
                    color="0.45",
                    va="center",
                    transform=axis.get_yaxis_transform(),
                )
        axis.set_xscale("log")
        axis.set_yticks(range(len(demos)), demos)
        _style(axis, label, "")
    axes[0].set_ylim(len(demos) - 0.5, -0.5)
    fig.suptitle("Derivative backend wall time · open markers indicate incomplete runs")
    return _finish(fig, path=path, dpi=160, close=True)


def plot_peak_track(frequencies, amplitudes, *, path=None, show=False):
    """Cubic resonance locus, with the sampled full-waveform peak on the ordinate."""
    panel = Panel(
        [(frequencies, amplitudes, "DOF 1")],
        "First-harmonic peak frequency (rad/s)",
        "Sampled peak absolute displacement",
    )
    return plot_panels([panel], path=path, show=show, close=not show)


def plot_blades(sweeps, output, *, show=False):
    """前两片的 x/y 频响 / Compare the first two blades for each preload."""
    for channel, component in enumerate(("x", "y")):
        panels = []
        for blade in range(2):
            index = 2 * blade + channel
            curves = [(s.values, s.amplitude[:, index], f"n0 = {p}") for p, s in sweeps.items()]
            panels.append(
                Panel(
                    curves,
                    FREQUENCY,
                    f"Peak absolute {component} displacement",
                    title=f"Blade {blade + 1}",
                )
            )
        plot_panels(
            panels,
            columns=2,
            sharex=True,
            sharey=True,
            close=not show,
            path=output / f"result_n0_blade_{component}.svg",
        )
    if show:
        plt.show()


def plot_gap(rows, *, integration, harmonics, path, show=False):
    """按刚度分组，不对频率重新排序 / Preserve fold order within each stiffness."""
    curves = [
        (
            [row["omega_rad_s"] for row in branch],
            [row["x_abs"] for row in branch],
            f"k = {branch[0]['stiffness']:.0e}",
        )
        for branch in rows
    ]
    response = Panel(
        curves,
        FREQUENCY,
        "Sampled peak absolute displacement",
        title=f"Gap oscillator ({integration}, H = {harmonics})",
    )
    return plot_panels([response], path=path, dpi=180, fig_size=(10, 4.5), show=show, close=True)


def plot_sweep(sweep, *, path, show=False, envelope=False):
    """单条扫频的各局部自由度 / Plot local DOFs or their absolute envelope."""
    if envelope:
        curves = [(sweep.values, sweep.amplitude.max(axis=1), None)]
    else:
        curves = [
            (sweep.values, amplitude, f"DOF {i}")
            for i, amplitude in enumerate(sweep.amplitude.T, 1)
        ]
    label = "Peak absolute displacement" if envelope else "Sampled peak absolute displacement"
    panel = Panel(curves, FREQUENCY, label)
    return plot_panels([panel], path=path, show=show, close=not show)


def plot_sweeps(
    sweeps,
    *,
    path,
    channel=0,
    xlabel=FREQUENCY,
    ylabel="Peak absolute displacement",
    show=False,
    close=False,
):
    """参数组的同一通道 / Compare one local channel across a labelled series."""
    curves = [(s.values, s.amplitude[:, channel], label) for label, s in sweeps]
    return plot_panels([Panel(curves, xlabel, ylabel)], path=path, show=show, close=close)


def plot_loops(sweeps, *, path=None, labels=(("Displacement", "Tangential force"),), show=False):
    """最后一个接受点的力–位移环 / Show the final loop of each labelled sweep."""
    panels = []
    for channel, (xlabel, ylabel) in enumerate(labels):
        curves = [(s.displacement[channel], s.force[channel], label) for label, s in sweeps]
        panels.append(Panel(curves, xlabel, ylabel))
    return plot_panels(panels, columns=2, path=path, show=show, close=not show)


def plot_friction_2d(sweeps, output, *, show=False):
    """切、法向频响与末点滞回环 / Tangential and normal responses and loops."""
    labels = []
    for channel, component in enumerate(("x", "y")):
        plot_sweeps(
            sweeps,
            channel=channel,
            ylabel=f"Peak absolute {component} displacement",
            path=output / f"result_friction_2d_{component}.svg",
            close=not show,
        )
        labels.append((f"{component} displacement", f"{component} force"))
    plot_loops(sweeps, path=output / "loops.svg", labels=labels, show=show)


def plot_derivatives(rows, *, path, show=False):
    """导数相对差与整段计时 / Matched coefficients and median CPU times."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout="constrained")
    y = np.arange(len(rows))
    axes[0, 0].set_yticks(y, [r["case"] for r in rows])
    axes[0, 0].set_ylim(len(rows) - 0.4, -1.25)
    panels = [
        ("Relative difference", "Analytic vs AD", ["rel_J", "rel_DvJ"]),
        ("Force + Jacobian", "Median (ms)", ["analytic_J_ms", "ad_J_ms"]),
        (
            "Force + Jacobian + directional derivative",
            "Median (ms)",
            ["analytic_DvJ_ms", "ad_DvJ_ms"],
        ),
        ("Newton solve", "Median (ms)", ["analytic_solve_ms", "ad_solve_ms"]),
    ]
    for axis, (title, label, keys) in zip(axes.flat, panels, strict=True):
        if keys[0] == "rel_J":
            legend, colors = ("J", r"$D_v J$"), ("#435d98", "#9b457c")
        else:
            legend, colors = ("Analytic", "AD"), ("#007970", "#bf5919")
        for key, name, color, offset in zip(keys, legend, colors, [-0.15, 0.15], strict=True):
            axis.scatter([r[key] for r in rows], y + offset, color=color, label=name, s=28)
        axis.set_xscale("log")
        axis.set_xlabel(label)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_axisbelow(True)
        axis.grid(axis="x", which="major", alpha=0.3)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(1, 1.03))
    return _finish(fig, path=path, dpi=155, show=show, close=not show)


def plot_workflow(curve, cases, peaks, *, path, show=False):
    """全局响应与共振附近放大 / Compare like-for-like first harmonic amplitudes."""
    response = [
        (curve.values, curve.harmonic_amplitude(i), f"DOF {i}") for i in range(curve.dof_count)
    ]
    zoom = [(c.values, c.harmonic_amplitude(), f"g={p['g']:g}, k={p['k']:g}") for p, c in cases]
    locus = ([p.frequency.item() for p in peaks], [p.amplitude for p in peaks])
    panels = [
        Panel(
            response,
            FREQUENCY,
            "First harmonic amplitude",
            "Coupled response  ·  g=1, k=2",
            peaks=[(locus[0][0], locus[1][0])],
        ),
        Panel(
            zoom,
            FREQUENCY,
            "First harmonic amplitude  ·  DOF 0",
            "Resonance detail",
            xlim=(6.1, 6.65),
            ylim=(2.35, 4.05),
            locus=locus,
        ),
    ]
    return plot_panels(
        panels, columns=2, path=path, dpi=155, show=show, close=not show, fig_size=(11, 4.1)
    )


def plot_stops(rows, states, pulses, omega, *, path, show=False):
    """三自由度频响和放大的接触窗 / Response and contact windows on the phase grid."""
    ink = "#153752"
    colors = ("#204C89", "#008B85", "#DB682C")
    fig = plt.figure(figsize=(11.2, 4.15))
    grid = fig.add_gridspec(
        1, 2, width_ratios=(1.65, 1), wspace=0.24, left=0.068, right=0.98, top=0.82, bottom=0.2
    )
    ax = fig.add_subplot(grid[0])
    freq = [r["omega_rad_s"] for r in rows]
    ax.axvline(omega, lw=1, color="#97aabd", ls=":")
    for i, c in enumerate(colors, 1):
        ax.plot(freq, [r[f"x{i}_mm"] for r in rows], color=c, lw=1.85, label=f"Mass {i}")
    amp = [_array(q).reshape(-1, 2, 3)[1, :, 0] for q in states]
    ax.scatter(
        [omega] * len(amp),
        1000 * np.linalg.norm(amp, axis=1),
        ec=ink,
        fc="white",
        s=28,
        zorder=5,
        lw=1.5,
    )
    ax.set(
        xlim=(40, 130),
        ylim=(0, 1.62),
        xlabel=r"Frequency $\omega$ (rad/s)",
        ylabel="Fundamental amplitude (mm)",
    )
    ax.set_title(
        r"Five solutions at $\omega=96$ rad/s",
        loc="left",
        pad=17,
        weight="bold",
        color=ink,
        fontsize=13,
    )
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.16)
    ax.set_axisbelow(True)
    ax.annotate(
        "Largest of five",
        xy=(omega, 1000 * np.linalg.norm(amp[0])),
        xytext=(80, 1.48),
        xycoords="data",
        color=ink,
        ha="center",
        fontsize=9,
        arrowprops=dict(arrowstyle="-", color=ink, shrinkB=6),
    )
    small = grid[1].subgridspec(3, 1, hspace=0.59)
    for i, ((samples, force), c) in enumerate(zip(pulses, colors, strict=True)):
        win = fig.add_subplot(small[i])
        win.fill_between(samples, force / 1000, color=c, alpha=0.12)
        win.plot(samples, force / 1000, color=c, lw=1.8)
        win.plot(samples[[0, -1]], force[[0, -1]] / 1000, "o", color=c, clip_on=False)
        win.set_xticks([samples[0], samples[-1]])
        win.set(xlim=(samples[0], samples[-1]), ylim=(0, force.max() / 680), yticks=[])
        win.text(
            0.99,
            0.80,
            f"Stop {i + 1}   {force.max() / 1000:.2f} kN",
            ha="right",
            color=c,
            transform=win.transAxes,
            fontsize=9,
            weight="bold",
        )
        win.tick_params(length=0, labelsize=9, colors=ink)
        win.spines[["left", "right", "top"]].set_visible(False)
        win.spines["bottom"].set_color("#adbeca")
        if i == 0:
            win.set_title(
                "Between adjacent samples",
                loc="left",
                pad=17,
                weight="bold",
                color=ink,
                fontsize=13,
            )
    win.set_xlabel(r"Phase index $1024\,\theta / (2\pi)$")
    return _finish(fig, path=path, dpi=180, show=show, close=True)


def plot_rub_peaks(paths, peaks, unbalances, frictions, gap, *, path, show=False):
    ink = "#16314B"
    palette = ["#778EA6", "#157F98", "#224FA2", "#07987B", "#DB6A31"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), facecolor="white")
    for ax, axis, settings in zip(axes, ("U", "mu"), (unbalances, frictions)):
        left = axis == "U"
        locus = [p for p in peaks if p["axis"] == axis]
        colors = palette if left else [palette[j] for j in (4, 3, 1, 0, 2)]
        for value, color in zip(settings, colors):
            u, mu = (value, 0.7) if left else (80, value)
            curve = paths[u, mu]
            label = str(value) if left else f"{value:.2f}"
            ax.plot(
                [c["omega_rad_s"] for c in curve],
                [c["radius_um"] for c in curve],
                color=color,
                lw=1.9,
                label=label,
            )
            marker = next(p for p in locus if p["U_g_mm"] == u and p["mu"] == mu)
            face = ink if marker["status"] == "stable" else "white"
            ax.scatter(
                marker["omega_rad_s"],
                marker["radius_um"],
                s=37,
                edgecolor=ink,
                facecolor=face,
                linewidth=1.5,
                zorder=5,
            )
        ax.plot(
            [p["omega_rad_s"] for p in locus],
            [p["radius_um"] for p in locus],
            lw=2.1,
            color=ink,
            ls=(0, (3, 1.7)),
            zorder=4,
        )
        ax.axhline(gap * 1e6, color="#95A6B4", ls=(0, (2, 3)), lw=1.15, zorder=1.8)
        ax.set_title(
            r"Unbalance $U$ (g mm)   /   $\mu=0.70$"
            if left
            else r"Friction $\mu$   /   $U=80$ g mm",
            loc="left",
            weight="bold",
            color=ink,
            fontsize=13,
            pad=31,
        )
        ax.set(
            xlim=(115, 285) if left else (166, 233),
            ylim=(10, 168) if left else (85, 168),
            xlabel=r"Rotor speed $\omega$ (rad/s)",
            ylabel=r"Orbit radius $R$ ($\mu$m)",
        )
        ax.grid(axis="y", color="#E0E9EF")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#4E6174", length=0, pad=5)
        ax.legend(
            frameon=False,
            ncols=5,
            loc="lower left",
            labelcolor=ink,
            mode="expand",
            bbox_to_anchor=(0, 1.0, 1, 0),
            handlelength=1.8,
            borderaxespad=0,
        )
    neutral = next(p for p in peaks if p["status"] == "neutral")
    x, y = neutral["omega_rad_s"], neutral["radius_um"]
    axes[1].scatter(x, y, color="#EF913D", marker="D", edgecolor=ink, s=60, zorder=7)
    axes[1].annotate(
        rf"Neutral at $\mu={neutral['mu']:.4f}$",
        (x, y),
        xytext=(168, 155),
        color=ink,
        arrowprops=dict(arrowstyle="-", color=ink, shrinkB=7),
    )
    axes[0].annotate(
        rf"Clearance  {gap * 1e6:g} $\mu$m",
        (123, gap * 1e6),
        xytext=(118, 128),
        color="#526C80",
        arrowprops=dict(
            arrowstyle="-", color="#526C80", connectionstyle="angle,angleA=180,angleB=90"
        ),
    )
    keys = [Line2D([], [], color=ink, ls="--", lw=2, label="Forced peak locus")]
    for label, face in (("Stable peak", ink), ("Unstable peak", "white")):
        keys.append(Line2D([], [], marker="o", ls="", mfc=face, mec=ink, mew=1.5, label=label))
    fig.legend(handles=keys, ncols=3, loc="lower center", frameon=False, labelcolor=ink)
    fig.subplots_adjust(left=0.073, right=0.977, bottom=0.205, top=0.80, wspace=0.26)
    return _finish(fig, path=path, dpi=180, show=show, close=True)


def plot_branch_stability(branches, folds, checks, drives, *, path, show=False):
    """频率折返处保留原顺序 / Draw each connected branch in continuation order."""
    colors = ("#2683c1", "#174771", "#008980")
    orange = "#dd6428"
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.85, bottom=0.265, wspace=0.32)
    for color, (w, amp, growth, slope, changes) in zip(colors, branches):
        spans = [0, *(changes + 1), len(w)]
        for a, b in zip(spans, spans[1:]):
            unstable = growth[a] > 0
            section = slice(a, b)
            for ax, values in zip(axes[:2], (amp, slope)):
                ax.plot(
                    w[section],
                    values[section],
                    color=color,
                    lw=1.8,
                    ls=(0, (3, 1.8)) if unstable else "-",
                )
    planes = np.array([[r["drive"], r["omega"]] for r in folds]).reshape(-1, 2, 2)
    drive = planes[:, 0, 0]
    high, low = planes[:, 0, 1], planes[:, 1, 1]
    axes[2].fill_betweenx(drive, low, high, color="#fff0df")
    axes[2].plot(low, drive, color=orange, lw=1.9)
    axes[2].plot(high, drive, color=orange, lw=1.9)
    for color, f in zip(colors, drives):
        pair = [r for r in folds if np.isclose(r["drive"], f)]
        loc = [r["omega"] for r in pair]
        axes[0].scatter(
            loc, [r["amplitude"] for r in pair], color=orange, ec="white", lw=0.7, zorder=4
        )
        axes[2].plot(loc, [f, f], color=color, marker="o", lw=1.4, ms=4)
    axes[2].text(2.26, 0.213, "3 solutions", ha="center", color="#87421b", fontsize=9)
    for ax, key in zip(axes[:2], ("amplitude", "dA_dk")):
        ax.axvline(checks[0]["omega"], color="#9baebc", lw=0.9, ls=":", zorder=0)
        ax.scatter(
            [row["omega"] for row in checks],
            [row[key] for row in checks],
            facecolor="white",
            edgecolor=colors[1],
            s=24,
            lw=1.3,
            zorder=5,
        )
    axes[0].set(xlim=(1.78, 2.75), ylim=(0, 1.44), ylabel=r"Relative amplitude $A$")
    axes[1].set(
        xlim=(1.78, 2.75), ylabel=r"$\partial A/\partial k$ at fixed $\omega$", ylim=(-2.55, 2.55)
    )
    axes[1].axhline(0, color="#9baebc", lw=0.7, zorder=0)
    axes[2].set(xlim=(1.95, 2.65), ylim=(0.088, 0.262), ylabel=r"Drive $F$")
    for ax, title in zip(axes, ("Folded response", "Stiffness sensitivity", "Neutral stability")):
        ax.set_title(title, loc="left", color="#17344c", fontweight="bold", fontsize=12, pad=10)
        ax.set_xlabel(r"Frequency $\omega$ (rad/s)")
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.18)
        ax.tick_params(labelsize=9)
    handles = [Line2D([], [], lw=2, color=c, label=f"F = {f:g}") for f, c in zip(drives, colors)]
    handles += [
        Line2D([], [], color="#425366", label="Stable"),
        Line2D([], [], color="#425366", ls="--", label="Unstable"),
        Line2D([], [], color=orange, marker="o", ls="", label="Fold"),
        Line2D([], [], color=colors[1], marker="o", mfc="white", ls="", label="Independent checks"),
    ]
    fig.legend(
        handles=handles,
        ncols=len(handles),
        frameon=False,
        fontsize=9,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
    )
    return _finish(fig, path=path, dpi=180, show=show, close=True)
