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


def plot_blades(sweeps, output=None, *, show=False):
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
            path=None if output is None else output / f"result_n0_blade_{component}.svg",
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


def plot_friction_2d(sweeps, output=None, *, show=False):
    """切、法向频响与末点滞回环 / Tangential and normal responses and loops."""
    labels = []
    for channel, component in enumerate(("x", "y")):
        plot_sweeps(
            sweeps,
            channel=channel,
            ylabel=f"Peak absolute {component} displacement",
            path=None if output is None else output / f"result_friction_2d_{component}.svg",
            close=not show,
        )
        labels.append((f"{component} displacement", f"{component} force"))
    plot_loops(
        sweeps, path=None if output is None else output / "loops.svg", labels=labels, show=show
    )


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


def plot_contact_sensitivity(rows, checks, parameters, *, path, show=False):
    """Compare cycle and periodic-tangent exponents along the same folded response."""

    def values(key):
        return np.array([float(r[key]) for r in rows])

    w, growth = values("omega"), values("growth")
    signs = growth > 0
    folds = np.flatnonzero(np.diff(signs))
    ink, stable, unstable = "#18384F", "#147F84", "#D25B21"
    colors = ("#2954AB", "#D25B21", "#00857F", "#8F4A91")
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.4), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.85, bottom=0.12, wspace=0.31, hspace=0.38)
    titles = (
        "Normal response",
        "Normal growth",
        "Tangential growth",
        "Tangential response",
        "Normal sensitivity",
        "Tangential sensitivity",
    )
    labels = (
        r"$A_{1y}$",
        r"$\sigma_y$ (1/s)",
        r"$\sigma_x$ (1/s)",
        r"$p\,\partial_p A_{1x}/A_{1x}$",
        r"$p\,\partial_p \sigma_y$ (1/s)",
        r"$p\,\partial_p \sigma_x$ (1/s)",
    )
    for ax, title, label in zip(axes.flat, titles, labels):
        ax.set_title(title, loc="left", color=ink, fontsize=11, weight="bold")
        ax.set(xlim=(10.12, 10.64), ylabel=label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.grid(alpha=0.18)
        ax.axvline(10.3, color="#8194A4", ls=":", lw=1, zorder=0)
    for ax, key in zip(axes[0], ("Ay", "sigma_y", "sigma_x")):
        data = values(key)
        for mask, color, style in [(~signs, stable, "-"), (signs, unstable, "--")]:
            ax.plot(w, np.where(mask, data, np.nan), color=color, lw=2, ls=style)
        verified = [r["value"] for r in checks if r["metric"] == key and r["parameter"] == "kx"]
        ax.scatter(
            [10.3] * len(verified), verified, facecolor="white", edgecolor=ink, zorder=6, s=27
        )
    axes[0, 1].axhline(0, lw=0.8, color=ink)
    axes[0, 2].plot(w, values("projected_x"), color="#788590", lw=1.6, ls="-.")
    # Draw each regular stretch separately. Do not join derivatives across a fold or state change.
    rules = np.array([r["sequence"] for r in rows])
    breaks = np.unique(np.r_[folds, np.flatnonzero(rules[:-1] != rules[1:])])
    for ax, metric in zip(axes[1], ("Ax", "sigma_y", "sigma_x")):
        ax.set_xlabel(r"Frequency $\omega$ (rad/s)")
        ax.set_yscale("symlog", linthresh=1)
        for (name, scale), color in zip(parameters.items(), colors):
            data = scale * values(f"d{metric}_{name}")
            if metric == "Ax":
                data /= values("Ax")
            data[folds] = np.nan
            data[folds + 1] = np.nan
            for part in np.split(np.arange(len(w)), breaks + 1):
                ax.plot(w[part], data[part], lw=1.45, color=color)
    keys = [
        Line2D([], [], color=stable, label="Stable"),
        Line2D([], [], color=unstable, ls="--", label="Unstable"),
        Line2D([], [], color="#788590", ls="-.", label="Periodic tangent"),
        Line2D([], [], marker="o", ls="", mfc="white", mec=ink, label="Re-solved"),
    ]
    keys += [
        Line2D([], [], color=c, label=t)
        for c, t in zip(colors, (r"$k_x$", r"$k_y$", r"$N_0$", r"$\mu$"))
    ]
    fig.legend(handles=keys, frameon=False, ncols=8, loc="upper center", fontsize=10)
    return _finish(fig, path=path, dpi=180, show=show, close=True)


def plot_contact_peaks(paths, peaks, *, path, show=False):
    """峰轨迹叠加弧长扫频 / Preserve the folded FRFs and each verified peak segment."""
    from itertools import groupby

    from matplotlib.patheffects import withStroke

    ink, red = "#142C45", "#B92654"
    palette = ("#8551B0", "#209FB7", "#285DB0", "#008574", "#D97523")
    columns = (
        ("kx", r"Tangential stiffness $k_x$", (2, 10, 30, 80, 160)),
        ("ky", r"Normal stiffness $k_y$", (5, 20, 40, 100, 180)),
        ("n0", r"Preload $N_0$", (-600, 0, 300, 700, 1200)),
        ("mu", r"Friction $\mu$", (0.02, 0.1, 0.3, 0.6, 1)),
    )
    panels = (
        ("x_main", "A1x", "Tangential · low\n" + r"$A_{1x}$", (5.3, 8.9), (0, 41)),
        ("x_local", "A1x", "Tangential · high\n" + r"$A_{1x}$", (10, 10.85), (1.25, 3.7)),
        ("y_main", "A1y", "Normal\n" + r"$A_{1y}$", (9, 12.4), (0, 29)),
    )
    # 子窗只改变显示范围，保留原始扫频顺序。Zoom without sorting by frequency.
    zoom = {
        ("ky", "x_main"): ((5.3, 8.9), (0, 9.35)),
        ("ky", "x_local"): ((9, 12.4), (0.8, 3.85)),
        ("n0", "x_main"): ((5.3, 8.9), (0, 43)),
        ("n0", "x_local"): ((8.9, 11.25), (1.65, 2.58)),
        ("mu", "x_local"): ((10.15, 10.7), (1.42, 2.47)),
        ("n0", "y_main"): ((8.4, 11.6), (0, 30)),
    }
    # 峰线两端的实际扫频 / Endpoints of the preload continuation.
    styles = {
        "open": ("#536376", "--", "s", "Separated"),
        "elastic": ("#562D43", ":", "^", "Fully stuck"),
    }
    tips = {(p["value"], p["target"]): p for p in peaks if p.get("limit") and p["kind"]}
    limits = {p["value"]: styles[p["limit"]] for p in tips.values()}

    def locus(ax, axis, target, field, colors):
        rows = [p for p in peaks if p["axis"] == axis and p["target"] == target]
        # 先分段再画，不能先删除缺失点。Keep missing rows as breaks in the locus.
        for segment, group in groupby(rows, key=lambda p: p["segment"]):
            if not segment:
                continue
            points = list(group)
            w = [p["omega_rad_s"] for p in points]
            y = [p[field] for p in points]
            ax.plot(
                w,
                y,
                color=ink,
                lw=2.1,
                zorder=4,
                path_effects=[withStroke(linewidth=3.6, foreground="white")],
            )
            unstable = [(p["growth"] or 0) > 0 for p in points]
            if any(unstable):
                part = np.where(unstable, y, np.nan)
                ax.plot(w, part, color="white", lw=3, zorder=5)
                ax.plot(w, part, color=red, ls="--", lw=2.1, zorder=5)
            for p in points:
                if p["value"] in colors or len(points) == 1:
                    extra = (p["growth"] or 0) > 0
                    face = "white" if extra else colors.get(p["value"], ink)
                    ax.scatter(
                        p["omega_rad_s"],
                        p[field],
                        s=37,
                        facecolor=face,
                        edgecolor=red if extra else "white",
                        lw=1.6 if extra else 1,
                        zorder=6,
                    )

    fig, axes = plt.subplots(3, 4, figsize=(13.6, 8.4))
    fig.subplots_adjust(left=0.079, right=0.982, bottom=0.13, top=0.899, hspace=0.28, wspace=0.22)
    for j, (axis, title, levels) in enumerate(columns):
        colors = dict(zip(levels, palette))
        for i, (target, field, label, xlim, ylim) in enumerate(panels):
            ax = axes[i, j]
            for value, color in colors.items():
                key = ("kx", 30) if value == levels[2] else (axis, value)
                # 折点在频窗外时分开绘制两支。Never join branches across the window edge.
                for curve in (paths[key], paths.get((*key, "upper"), ())):
                    if curve:
                        ax.plot(
                            [r["omega_rad_s"] for r in curve],
                            [r[field] for r in curve],
                            color=color,
                            lw=1.55,
                        )
            locus(ax, axis, target, field, colors)
            if axis == "n0":
                for value, (color, ls, marker, _) in limits.items():
                    curve = paths[axis, value]
                    ax.plot(
                        [r["omega_rad_s"] for r in curve],
                        [r[field] for r in curve],
                        color=color,
                        ls=ls,
                        lw=1.7,
                    )
                    if p := tips.get((value, target)):
                        ax.scatter(
                            p["omega_rad_s"],
                            p[field],
                            marker=marker,
                            s=75,
                            facecolor="white",
                            edgecolor=color,
                            lw=1.6,
                            zorder=5,
                        )
            if target == "x_local" and axis == "mu":
                locus(ax, axis, "x_unstable", field, colors)
            xlim, ylim = zoom.get((axis, target), (xlim, ylim))
            ax.set(xlim=xlim, ylim=ylim)
            ax.locator_params(axis="x", nbins=5)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y", color="#D9E4EC", lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors="#4A6274", labelsize=9, length=0, pad=4)
            if j == 0:
                ax.set_ylabel(label, color=ink, fontsize=11, labelpad=7)
            if i == 0:
                ax.set_title(title, pad=26, color=ink, fontweight="bold", fontsize=12)
                ax.legend(
                    handles=[
                        Line2D([], [], color=c, lw=2.4, label=f"{v:g}") for v, c in colors.items()
                    ],
                    frameon=False,
                    fontsize=9,
                    ncols=5,
                    mode="expand",
                    loc="lower left",
                    bbox_to_anchor=(0, 1, 1, 0),
                    handlelength=1.15,
                    borderaxespad=0,
                    handletextpad=0.3,
                )
            if axis == "ky" and target == "x_main":
                # 近重合的切向共振峰。Only the corrected peaks are magnified here.
                inset = ax.inset_axes([0.47, 0.15, 0.46, 0.34])
                locus(inset, axis, target, field, colors)
                inset.set(
                    xlim=(6.986, 6.998),
                    ylim=(8.706, 8.735),
                    xticks=[6.988, 6.995],
                    yticks=[8.71, 8.73],
                )
                inset.tick_params(labelsize=8, colors="#405E71", length=2, pad=2)
                inset.spines[:].set_color("#B6CAD5")
            if i == 2 and axis in ("kx", "mu"):
                ax.text(
                    0.75,
                    0.79,
                    "Coincident FRFs",
                    ha="center",
                    color="#405E71",
                    fontsize=9,
                    transform=ax.transAxes,
                )
    keys = [
        Line2D([], [], color=ink, lw=2, label="Forced peak locus"),
        Line2D([], [], color=palette[2], marker="o", ls="", label="Peak on a displayed FRF"),
    ]
    if any((p["growth"] or 0) > 0 for p in peaks):
        keys.append(
            Line2D(
                [],
                [],
                color=red,
                marker="o",
                markerfacecolor="white",
                ls="--",
                lw=2,
                label="Unstable peak locus",
            )
        )
    for value, (color, ls, marker, name) in limits.items():
        keys.append(
            Line2D(
                [],
                [],
                color=color,
                marker=marker,
                markerfacecolor="white",
                ls=ls,
                label=rf"{name} ($N_0={value:g}$)",
            )
        )
    fig.legend(
        handles=keys,
        frameon=False,
        loc="lower center",
        ncols=len(keys),
        labelcolor=ink,
        fontsize=10,
    )
    fig.text(
        0.53, 0.064, r"Excitation frequency $\omega$ (rad/s)", ha="center", color=ink, fontsize=11
    )
    return _finish(fig, path=path, dpi=180, show=show, close=True)


def plot_preload_peaks(peaks, *, path=None, show=False):
    """跟踪峰频、峰高及两处局部变化 / Resolve overlapping peaks on a preload axis."""
    ink, red = "#142C45", "#B92654"
    families = {
        "x_main": ("Tangential · low", "#285DB0", "A1x"),
        "x_local": ("Tangential · high", "#008574", "A1x"),
        "y_main": ("Normal", "#D97523", "A1y"),
    }
    rows = [r for r in peaks if r["axis"] == "n0"]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.1))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.1, top=0.86, hspace=0.49, wspace=0.24)
    freq, amp, stability, corner = axes.flat
    for target, (name, color, field) in families.items():
        group = [r for r in rows if r["target"] == target]
        # 未检出的次峰保留 NaN / Missing local maxima break both curves.
        n = [r["value"] for r in group]
        for ax, key in ((freq, "omega_rad_s"), (amp, field)):
            a = [r[key] if r["kind"] else np.nan for r in group]
            ax.plot(n, a, color=color, lw=1.9, marker=".", ms=3, label=name)
            for j, marker in ((0, "s"), (-1, "^")):
                if group[j].get("limit") and group[j]["kind"]:
                    ax.scatter(
                        n[j], a[j], marker=marker, s=45, fc="white", ec=color, lw=1.6, zorder=3
                    )
    for ax in (freq, amp):
        ax.axvline(0, lw=1, ls=":", color="#8595AC")
        ax.set(xlabel=r"Preload $N_0$", xticks=[-1200, 0, 1000, 2000, 3000, 4000])
    freq.set(ylabel=r"$\omega_p$ (rad/s)", ylim=(5.8, 11.5))
    amp.set(ylabel=r"$A_1$", ylim=(0, 43))

    high = [r for r in rows if r["target"] == "x_local" and -850 <= r["value"] <= -400]
    n = np.array([r["value"] for r in high])
    growth = np.array([r["growth"] for r in high], dtype=float)
    stability.axhline(0, color="#8595AC", lw=1)
    stability.plot(n, growth, color=ink, lw=1.5)
    stability.scatter(n, growth, s=25, c=np.where(growth > 0, red, ink), zorder=3)
    stability.fill_between(n, 0, growth, where=growth > 0, color=red, alpha=0.1, interpolate=True)
    stability.set(xlabel=r"Preload $N_0$", ylabel=r"Growth rate $\sigma$ (s$^{-1}$)")

    low = [r for r in rows if r["target"] == "x_main" and 2989.976 <= r["value"] < 2990]
    for r in low:
        sharp = r["kind"] == "corner"
        corner.scatter(
            r["value"] - 2989,
            r["omega_rad_s"],
            color=red if sharp else ink,
            marker="D" if sharp else "o",
            s=32,
            zorder=3,
        )
    corner.set(xlabel=r"$N_0-2989$", ylabel=r"$\omega_p$ (rad/s)")
    corner.ticklabel_format(useOffset=False, style="plain")
    corner.legend(
        handles=[
            Line2D([], [], ls="", marker=m, color=c, label=t)
            for m, c, t in (("o", ink, "Stationary"), ("D", red, "Corner"))
        ],
        loc="upper left",
        frameon=False,
        fontsize=9,
    )
    titles = (
        "Peak frequency",
        "Peak amplitude",
        "High tangential peak · stability",
        "Low tangential peak · onset of stick",
    )
    for ax, title in zip(axes.flat, titles, strict=True):
        ax.set_title(title, loc="left", fontsize=11, color=ink, fontweight="bold", pad=8)
        ax.grid(axis="y", color="#D9E4EC")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#4A6274", length=0, pad=4, labelsize=9)
    keys = freq.get_legend_handles_labels()[0]
    keys.extend(
        [
            Line2D([], [], marker=m, ls="", mfc="white", mec=ink, label=t)
            for m, t in (("s", "Separated"), ("^", "Fully stuck"))
        ]
    )
    fig.legend(handles=keys, loc="upper center", ncols=5, frameon=False, labelcolor=ink)
    return _finish(fig, path=path, dpi=180, show=show, close=True)


def plot_contact_wide(paths, peaks, *, path, show=False):
    """宽域扫参 / Compare peak families without sorting a folded FRF by frequency."""
    ink, blue, green, orange = "#17344C", "#2659A8", "#008780", "#D15B27"
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.3))
    fig.subplots_adjust(left=0.075, right=0.976, top=0.92, bottom=0.09, wspace=0.22, hspace=0.42)
    a, b, c, d = axes.flat
    titles = (
        "Peak exchange",
        r"Local peaks at $\mu=0.02$",
        "Low preload",
        "Contact at the high-frequency peak",
    )
    for ax, title in zip(axes.flat, titles):
        _style(ax, FREQUENCY, r"Tangential amplitude $A_{1x}$", legend=False)
        ax.set_title(title, loc="left", color=ink, fontweight="bold", fontsize=12, pad=10)
        ax.tick_params(labelsize=9)

    # 同一工况的四种参数标签可以共用一条基准曲线。Reuse the baseline only at its own settings.
    base = (("kx", 30), ("ky", 40), ("n0", 300), ("mu", 0.3))

    def case(axis, value):
        key = (axis, value)
        if key in base and key not in paths:
            return next(k for k in base if k in paths)
        return key

    def curve(axis, value):
        rows = paths[case(axis, value)]
        return np.array([(r["omega_rad_s"], r["A1x"]) for r in rows]).reshape(-1, 2).T

    def maxima(axis, value, lo, hi):
        axis, value = case(axis, value)
        return [
            p
            for p in peaks
            if p["axis"] == axis
            and p["value"] == value
            and p["dof"] == "x"
            and p["kind"] == "stationary"
            and lo <= p["omega_rad_s"] < hi
        ]

    # Missing or ambiguous maxima break the locus. Equal height is a graphical interpolation.
    # 缺失或多峰处断线，等高位置只作插值标注。
    grid = sorted({v for axis, v in paths if axis == "kx" and 20 <= v <= 160})
    bands = []
    for lo, hi, color, label in [
        (5.5, 9.5, blue, "Low frequency"),
        (9.5, 12, green, "High frequency"),
    ]:
        groups = [maxima("kx", v, lo, hi) for v in grid]
        y = np.array([g[0]["A1x"] if len(g) == 1 else np.nan for g in groups])
        bands.append(y)
        a.plot(grid, y, "o-", color=color, lw=2, ms=4, label=label)
    delta = bands[0] - bands[1]
    for i in np.flatnonzero((delta[:-1] > 0) & (delta[1:] <= 0)):
        t = delta[i] / (delta[i] - delta[i + 1])
        k = grid[i] + t * (grid[i + 1] - grid[i])
        height = bands[0][i] + t * (bands[0][i + 1] - bands[0][i])
        a.scatter(k, height, s=55, color=ink, edgecolors="white", zorder=4)
        a.annotate(
            rf"$k_x \approx {k:.0f}$",
            (k, height),
            xytext=(0, 40),
            textcoords="offset points",
            ha="center",
            color=ink,
            arrowprops=dict(arrowstyle="-", color=ink),
        )
    a.set(xlabel=r"Tangential stiffness $k_x$", ylabel=r"Peak amplitude $A_{1x}$")
    a.legend(frameon=False, fontsize=9)

    # 判稳只针对校正后的峰。A line carries no stability label between these points.
    b.plot(*curve("mu", 0.02), lw=2, color=blue)
    b.set(xlim=(10.24, 10.42), ylim=(1.51, 1.59))
    for p in maxima("mu", 0.02, *b.get_xlim()):
        growth = p["growth"]
        if growth is None or abs(growth) < 1e-8:
            continue
        stable = growth < 0
        color = green if stable else orange
        w, y = p["omega_rad_s"], p["A1x"]
        b.scatter(
            w, y, s=60, edgecolor=color, facecolor=color if stable else "white", lw=2, zorder=4
        )
        b.annotate(
            f"{'Stable' if stable else 'Unstable'}  {w:.4f}",
            (w, y),
            xytext=(0, -20) if stable else (78, 14),
            textcoords="offset points",
            ha="center",
            color=color,
            arrowprops=None if stable else dict(arrowstyle="-", color=color, shrinkB=6),
        )

    c.set(xlim=(4.2, 6.7))
    for n, color in [(300, blue), (10, orange)]:
        c.plot(*curve("n0", n), lw=2, color=color, label=rf"$N_0={n}$")
    c.legend(loc="upper center", frameon=False, fontsize=9, bbox_to_anchor=(0.65, 1.0))
    for p in maxima("n0", 10, 4.2, 5.5):
        w, y = p["omega_rad_s"], p["A1x"]
        zoom = c.inset_axes([0.085, 0.55, 0.38, 0.36])
        zoom.plot(*curve("n0", 10), lw=1.7, color=orange)
        zoom.set(xlim=(w - 0.08, w + 0.1), ylim=(0.95 * y, 1.03 * y))
        zoom.tick_params(labelsize=8)
        for ax in (c, zoom):
            ax.scatter(w, y, s=40, facecolor=orange, edgecolor="white", zorder=4)
        c.annotate(
            "",
            (w, y),
            xytext=(0.275, 0.455),
            textcoords="axes fraction",
            arrowprops=dict(arrowstyle="->", color=ink, lw=0.9, shrinkB=6),
        )
        break

    d.set(xlim=(9.2, 11.2), ylim=(1.5, 4.35))
    for k, color in [(10, green), (40, blue)]:
        d.plot(*curve("ky", k), lw=2, color=color, label=rf"$k_y={k}$")
        for p in maxima("ky", k, *d.get_xlim()):
            w, y = p["omega_rad_s"], p["A1x"]
            d.scatter(w, y, s=48, facecolor=color, edgecolor="white", zorder=4)
            d.annotate(
                f"{p['open_fraction']:.1%} open",
                (w, y),
                xytext=(12, 23),
                textcoords="offset points",
                color=color,
                fontsize=9,
                arrowprops=dict(arrowstyle="-", color=color, shrinkB=5),
            )
    d.legend(frameon=False, fontsize=9, loc="upper right")
    return _finish(fig, path=path, dpi=180, show=show, close=True)


def plot_contact_map(paths, peaks, *, path, show=False):
    """宽域峰值分布 / Show corrected maxima without inferring connections across cases."""
    from matplotlib.ticker import NullLocator

    columns = (
        ("kx", r"Tangential stiffness $k_x$", 30, [2, 5, 10, 20, 40, 80, 160]),
        ("ky", r"Normal stiffness $k_y$", 40, [5, 10, 20, 40, 80, 180]),
        ("n0", r"Preload $N_0$", 300, [10, 20, 50, 100, 300, 600, 1200]),
        ("mu", r"Friction $\mu$", 0.3, [0.02, 0.05, 0.1, 0.2, 0.5, 1]),
    )
    styles = {
        ("x", "stable"): ("o", 4, "#2458AB", "#2458AB"),
        ("y", "stable"): ("D", 6, "#00867B", "none"),
        ("x", "unstable"): ("^", 6, "#D15B27", "#D15B27"),
        ("y", "unstable"): ("v", 7, "#D15B27", "none"),
        ("x", "unclassified"): ("o", 6, "#17344C", "none"),
        ("y", "unclassified"): ("D", 6, "#17344C", "none"),
    }
    fig, axes = plt.subplots(2, 4, figsize=(12.6, 6.2), sharex="col", sharey="row")
    fig.subplots_adjust(left=0.07, right=0.984, top=0.815, bottom=0.105, wspace=0.12, hspace=0.14)
    handles = {}
    base = next(((k, v) for k, _, v, _ in columns if (k, v) in paths), None)
    for (key, title, ref, ticks), (top, bottom) in zip(columns, axes.T):
        # 基准仅求解一次，在每个参数的对应横坐标处绘制。Reuse the shared baseline.
        groups = {}
        for p in peaks:
            if p["kind"] != "stationary":
                continue
            if p["axis"] == key:
                x = p["value"]
            elif (p["axis"], p["value"]) == base and (key, ref) not in paths:
                x = ref
            else:
                continue
            growth, dof = p["growth"], p["dof"]
            state = "unclassified"
            if growth is not None and abs(growth) >= 1e-8:
                state = "stable" if growth < 0 else "unstable"
            groups.setdefault((dof, state), []).append((x, p["omega_rad_s"], p["A1" + dof]))

        top.set_title(title, fontsize=12, color="#17344C", fontweight="bold", pad=10)
        bottom.set_xscale("log")
        bottom.set_xticks(ticks, [f"{v:g}" for v in ticks])
        bottom.xaxis.set_minor_locator(NullLocator())
        for ax in (top, bottom):
            ax.tick_params(labelsize=9)
            ax.grid(axis="y", color="#DAE2E9", lw=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            baseline = ax.axvline(ref, color="#7B8FA2", ls=":", lw=1.4, zorder=1)
        for group, (marker, size, edge, face) in styles.items():
            if group not in groups:
                continue
            x, w, amplitude = np.array(groups[group]).T
            for ax, y in ((top, w), (bottom, amplitude)):
                (handles[group],) = ax.plot(x, y, ls="", marker=marker, ms=size, mec=edge, mfc=face)

    axes[0, 0].set(ylabel=r"Peak frequency $\omega$ [rad/s]", yticks=[3, 5, 7, 9, 11, 13])
    amp = axes[1, 0]
    amp.set(yscale="log", ylabel=r"Peak amplitude $A_1$")
    ticks = [1, 2, 5, 10, 20, 40]
    amp.set_yticks(ticks, ticks)
    amp.yaxis.set_minor_locator(NullLocator())
    order = [key for key in styles if key in handles]
    fig.legend(
        [handles[key] for key in order] + [baseline],
        [f"{dof} · {state}" for dof, state in order] + ["Baseline"],
        loc="upper center",
        ncol=len(order) + 1,
        frameon=False,
        bbox_to_anchor=(0.52, 0.98),
    )
    return _finish(fig, path=path, dpi=180, show=show, close=True)


def plot_separation_bands(bands, peaks, grazings, *, path, show=False):
    """两个低频局部窗口 / Read the open intervals vertically at fixed frequency."""
    ink, blue, teal, amber = "#17344C", "#2659A8", "#008780", "#C65823"
    fig, axes = plt.subplots(3, 2, figsize=(11, 6.8), sharex="col", height_ratios=[1, 1, 1.35])
    fig.subplots_adjust(left=0.10, right=0.97, top=0.88, bottom=0.10, wspace=0.22, hspace=0.15)
    for column, (w, amplitudes, phase, trial) in zip(axes.T, bands, strict=True):
        left, right = sorted(p["omega"] for p in grazings if w[0] < p["omega"] < w[-1])
        column[0].set_title(
            f"Two separations per cycle   {left:.5f} – {right:.5f} rad/s",
            loc="left",
            pad=11,
            color=ink,
            fontsize=11,
            fontweight="bold",
        )
        for ax, y, dof, color in zip(column[:2], amplitudes.T, "xy", [blue, teal]):
            ax.axvspan(left, right, color="#FFF0E3")
            ax.plot(w, y, lw=2, color=color)
            ax.set_ylabel(rf"$A_{{1{dof}}}$")
            ax.grid(axis="y", alpha=0.18)
            for p in peaks:
                if (
                    p["axis"] == "n0"
                    and p["value"] == 10
                    and p["H"] == 20
                    and p["dof"] == dof
                    and w[0] < p["omega_rad_s"] < w[-1]
                ):
                    ax.scatter(
                        p["omega_rad_s"], p["A1" + dof], s=45, color=color, ec="white", zorder=4
                    )
        # The phase cut is inside a closed interval throughout each band.
        ax = column[-1]
        ax.contourf(
            w, phase, trial.T, levels=[trial.min(), 0, trial.max()], colors=["#F5BA84", "#E5F4F3"]
        )
        ax.contour(w, phase, trial.T, levels=[0], colors=[amber], linewidths=1.2)
        ax.set(xlabel=FREQUENCY, ylabel=r"Phase $\theta / 2\pi$", yticks=[0.2, 0.4, 0.6, 0.8, 1])
        ax.text(0.04, 0.62, "Open", color="#75330E", transform=ax.transAxes, fontsize=10)
        ax.text(0.04, 0.075, "Closed", color="#075E59", transform=ax.transAxes, fontsize=10)
        for ax in column:
            ax.set_xlim(w[0], w[-1])
            for cut in (left, right):
                ax.axvline(cut, color=ink, lw=1, ls="--")
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9)
    return _finish(fig, path=path, dpi=180, show=show, close=True)


def plot_contact_boundary(response, rows, *, path, show=False):
    """仅标记法向分块 / The tangential memory modes are outside this calculation."""
    from matplotlib.colors import LinearSegmentedColormap

    blue, green, orange = "#20579a", "#008780", "#d86225"
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 4.0))
    fig.subplots_adjust(left=0.066, right=0.985, bottom=0.275, top=0.811, wspace=0.345)
    a, b, c = axes
    w, peak, growth = np.array([[r["omega"], r["y_abs"], r["growth"]] for r in response]).T
    for keep, color, label, ls in [
        (growth < 0, blue, "Stable", "-"),
        (growth > 0, orange, "Unstable", "--"),
    ]:
        a.plot(w, np.where(keep, peak, np.nan), c=color, ls=ls, lw=2, label=label)
    neutral = [r for r in rows if r["target"] == 0]
    original = [r for r in neutral if r["ky"] == 40 and r["n0"] == 300]
    a.scatter(
        [r["omega"] for r in original],
        [r["y_abs"] for r in original],
        color=green,
        ec="white",
        s=46,
        zorder=4,
        label="Neutral",
    )
    a.set(xlabel=r"Frequency $\omega$ (rad/s)", ylabel=r"Peak $|y|$", ylim=(6, 26.5))
    a.legend(loc="lower right", fontsize=8, frameon=False)

    for target, color, style in [(-0.1, blue, ":"), (0, green, "-"), (0.1, orange, "--")]:
        for family in ("short", "long"):
            selected = sorted(
                [
                    r
                    for r in rows
                    if r["branch"] == family and r["ky"] == 40 and r["target"] == target
                ],
                key=lambda r: r["n0"],
            )
            b.plot(
                [r["n0"] for r in selected],
                [100 * r["open_fraction"] for r in selected],
                c=color,
                lw=2,
                ls=style,
                label=rf"$s={target:g}$" if family == "short" else None,
            )
    b.scatter(
        [300, 300],
        [100 * r["open_fraction"] for r in original],
        color=green,
        ec="white",
        s=46,
        zorder=4,
    )
    b.set(xlabel=r"Preload $N_0$", ylabel="Time in separation (%)")
    b.legend(
        ncols=3,
        loc="upper center",
        fontsize=8,
        frameon=False,
        handlelength=1.7,
        columnspacing=1.2,
        bbox_to_anchor=(0.5, -0.25),
    )
    preload = np.unique([r["n0"] for r in neutral])
    ky = np.unique([r["ky"] for r in neutral])
    freq = {(r["ky"], r["n0"], r["branch"]): r["omega"] for r in neutral}
    width = np.array([[freq[k, n, "short"] - freq[k, n, "long"] for n in preload] for k in ky])
    cmap = LinearSegmentedColormap.from_list("width", ["#e6f5f5", "#54bbb0", "#145088"])
    c.contourf(preload, ky, width, levels=24, cmap=cmap)
    contours = c.contour(
        preload, ky, width, levels=[0.2, 0.4, 0.6, 0.8, 1.0], colors="#17344c", linewidths=0.7
    )
    c.clabel(
        contours,
        fmt="%.1f",
        fontsize=9,
        inline=True,
        manual=[(305, 45), (330, 59), (350, 73), (375, 85), (420, 98)],
        colors=["#17344c"] * 3 + ["white"] * 2,
    )
    c.scatter(300, 40, s=46, c=green, ec="white", zorder=4, clip_on=False)
    c.set(xlabel=r"Preload $N_0$", ylabel=r"Contact stiffness $k_y$")
    for ax, title in zip(axes, ("Normal response", "Target growth (s⁻¹)", "Fold spacing (rad/s)")):
        ax.set_title(title, loc="left", color="#17344c", fontweight="bold", fontsize=12, pad=10)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=9)
        if ax is not c:
            ax.grid(alpha=0.16)
    return _finish(fig, path=path, dpi=180, show=show, close=True)


def plot_isola(curves, sections, *, path, show=False):
    """Wang §4.1, Figs. 6 and 9. Each line follows one connected component."""
    navy, teal, orange, grey = "#133352", "#007D82", "#C34E19", "#8795A7"
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(11.4, 6.8), layout="constrained")
    for ax, h, title in (
        (a, 1, "A    One harmonic"),
        (b, 1, "B    Same root count, different branches"),
        (c, 10, "C    Ten harmonics"),
        (d, 10, "D    Additional folds near 39 Hz"),
    ):
        if h == 10:
            ax.plot(*curves[1, "main"], "--", color=grey, lw=1.35, label="H = 1")
        color = navy if h == 1 else teal
        ax.plot(*curves[h, "main"], color=color, lw=1.8, label=f"Main  ·  H = {h}")
        if ax is not d:
            ax.plot(*curves[h, "isola"], color=orange, lw=2.1, label="Isola")
        _style(ax, "Excitation frequency (Hz)", r"Peak $|x_4-x_3|$ (µm)", legend=False)
        ax.set_title(title, color=navy, loc="left", pad=10, weight="bold")
        if ax is not b:
            ax.legend(frameon=False, fontsize=9, loc="upper right" if ax is not d else "upper left")
    a.set(xlim=(10, 100), ylim=(0, 72))
    c.set(xlim=(10, 100), ylim=(0, 88))
    b.set(xlim=(61, 85), ylim=(6, 56), xticks=[62, 66, 70, 74, 78, 80, 84])
    d.set(xlim=(34, 44), ylim=(40, 85))
    for f, text in [(70, "1 main + 2 isola"), (80, "3 main")]:
        b.axvline(f, ls=":", color=grey, lw=1.2)
        b.text(f, 52, text, color=navy, ha="center", fontsize=9, weight="bold")
    for row in sections:
        if row["H"] == 1 and row["Hz"] in (70, 80):
            edge = orange if row["branch"] == "isola" else navy
            b.scatter(row["Hz"], row["peak_um"], s=36, fc="white", ec=edge, lw=1.7, zorder=5)
    a.axvspan(61, 85, color=navy, alpha=0.045)
    c.axvspan(34, 44, color=teal, alpha=0.08)
    c.annotate(
        "18.8 Hz",
        xy=(18.8, 33),
        xytext=(12, 55),
        color=navy,
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color=navy),
    )
    return _finish(fig, path=path, dpi=165, show=show, close=not show)


def plot_isola_orders(orbits, response, errors, spectrum, *, path, show=False):
    """Wang §4.1, Figs. 7, 8 and 10. Compare the same orbit across HB orders."""
    colors = ("#C34E19", "#007D82", "#133352")
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(11.4, 6.8), layout="constrained")
    for i, (label, color) in enumerate(zip(("Inner", "Middle", "Outer"), colors)):
        for h, (x, v) in orbits.items():
            a.plot(x[i], v[i], color=color, ls="--" if h == 1 else "-", lw=1.4)
        b.semilogy(
            np.arange(1, len(errors) + 1),
            errors[:, i],
            "o-",
            label=label,
            color=color,
            lw=1.45,
            ms=3.8,
        )
    b.axhline(1e-6, color="#8795A7", ls=":", lw=1.2)
    for h, (x, v) in response.items():
        c.plot(
            x,
            v,
            label=f"H = {h}",
            color=colors[2] if h == 1 else colors[1],
            lw=1.7,
            ls="--" if h == 1 else "-",
        )
    bars = d.bar(np.arange(1, len(spectrum) + 1), spectrum, color=colors[1], width=0.62)
    d.bar_label(
        bars, labels=[f"{r:.3f}" if r > 1e-3 else "" for r in spectrum], fontsize=9, padding=3
    )
    d.set(ylim=(0, 1.15), xticks=range(1, len(spectrum) + 1))
    for ax in (a, c):
        _style(ax, "Relative displacement (µm)", "Relative velocity (mm/s)")
    _style(b, "Harmonic order H", "Relative error vs H = 20")
    _style(d, "Harmonic number h", r"$|r_h|/|r_1|$")
    for ax, title in zip(
        (a, b, c, d),
        (
            "A    70 Hz   ·   H = 1 dashed, H = 3 solid",
            "B    70 Hz   ·   Four-mass coefficient error",
            "C    39 Hz   ·   Relative motion",
            "D    39 Hz   ·   Normalized spectrum at H = 10",
        ),
    ):
        ax.set_title(title, loc="left", pad=10, color=colors[-1], weight="bold")
    return _finish(fig, path=path, dpi=165, show=show, close=not show)
