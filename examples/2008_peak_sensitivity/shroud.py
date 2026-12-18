"""2008 / 2009 峰值导数 / Compare stationary peak sensitivities with independent re-peaking."""

import numpy as np

from examples.shroud.model import problem
from examples.shroud.output import plot, save, table
from examples.shroud.response import amplitude, follow, peak_derivative

PAPER = "2008_peak_sensitivity"


def main():
    rows = []
    seed = None
    for i, p in enumerate(np.geomspace(0.24, 7, 31)):
        hb = problem(p)
        seed = follow(hb, seed)
        f, q = seed
        for name, value in dict(n0=p, mu=0.3, kx=0.10, ky=0.22).items():
            df, da = peak_derivative(hb, f, q, name)
            row = dict(
                p_N=p,
                parameter=name,
                value=value,
                Hz=f,
                axial_um=amplitude(q) / 2,
                df_dp=df,
                dA_dp=da,
                fd_f=None,
                fd_A=None,
            )
            if i % 5 == 0:
                step = value * 1e-4
                peaks = []
                for delta in (-step, step):
                    model = hb.with_parameters(**{name: value + delta})
                    hz, x = follow(model, seed)
                    peaks.append([hz, amplitude(x) / 2])
                row["fd_f"], row["fd_A"] = np.diff(peaks, axis=0)[0] / (2 * step)
            rows.append(row)
    errors = [
        abs(r[k] - r[fd]) / (1 + abs(r[k]))
        for r in rows
        if r["fd_f"] is not None
        for k, fd in [("df_dp", "fd_f"), ("dA_dp", "fd_A")]
    ]
    print("Maximum scaled derivative error", max(errors))
    table(PAPER, "peak_derivatives", rows)
    fig, axes = plot()
    for ax, k, fd, denom, label in zip(
        axes,
        ("df_dp", "dA_dp"),
        ("fd_f", "fd_A"),
        ("Hz", "axial_um"),
        ("Peak frequency", "Peak amplitude"),
    ):
        for name, title in zip(
            ("n0", "mu", "kx", "ky"),
            ("Preload", "Friction", "Tangential stiffness", "Normal stiffness"),
        ):
            sub = [r for r in rows if r["parameter"] == name]
            (line,) = ax.semilogx(
                [r["p_N"] for r in sub], [r[k] * r["value"] / r[denom] for r in sub], label=title
            )
            check = [r for r in sub if r[fd] is not None]
            ax.scatter(
                [r["p_N"] for r in check],
                [r[fd] * r["value"] / r[denom] for r in check],
                facecolors="none",
                edgecolors=line.get_color(),
                s=24,
            )
        ax.set(title=label, xlabel="Preload (N)", ylabel="Normalized peak sensitivity")
    axes[0].legend(fontsize=8)
    save(PAPER, "peak_derivatives", fig)


if __name__ == "__main__":
    main()
