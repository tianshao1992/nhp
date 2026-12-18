"""2005 响应灵敏度 / At fixed f compare local HB derivatives with fresh equilibria."""

import numpy as np

from examples.shroud.model import problem
from examples.shroud.output import plot, save, table
from examples.shroud.response import amplitude, slope, solve

PAPER = "2005_response_sensitivity"
PARAMS = {"n0": 1.3, "mu": 0.30, "kx": 0.10, "ky": 0.22}
LABELS = ("Preload", "Friction", "Tangential stiffness", "Normal stiffness")


def main():
    hb = problem(PARAMS["n0"])
    rows = []
    q = None
    frequencies = np.linspace(2630, 2930, 101)
    for i, f in enumerate(frequencies):
        q = solve(hb, f, q)
        for name, value in PARAMS.items():
            da = slope(hb, f, q, name) / 2
            row = dict(
                Hz=f,
                axial_um=amplitude(q) / 2,
                parameter=name,
                dA_dp=da,
                normalized=value * da / (amplitude(q) / 2),
                FD=None,
            )
            if i % 5 == 0:
                dp = value * 1e-4

                def height(delta):
                    varied = hb.with_parameters(**{name: value + delta})
                    return amplitude(solve(varied, f, q)) / 2

                row["FD"] = (height(dp) - height(-dp)) / (2 * dp)
            rows.append(row)
    err = max(
        abs(r["dA_dp"] - r["FD"]) / (1 + abs(r["dA_dp"])) for r in rows if r["FD"] is not None
    )
    print("Max scaled re-solve error", err)
    table(PAPER, "sensitivity", rows)
    fig, (ax, bx) = plot()
    ax.plot(frequencies, [r["axial_um"] for r in rows if r["parameter"] == "n0"])
    ax.set(title="Preload 1.3 N   /   EO4", xlabel="Frequency (Hz)", ylabel="Axial amplitude (µm)")
    for name, label in zip(PARAMS, LABELS):
        sub = [r for r in rows if r["parameter"] == name]
        (line,) = bx.plot(frequencies, [r["normalized"] for r in sub], label=label)
        pts = [r for r in sub if r["FD"] is not None]
        bx.scatter(
            [r["Hz"] for r in pts],
            [r["FD"] * PARAMS[name] / r["axial_um"] for r in pts],
            s=17,
            edgecolors=line.get_color(),
            facecolors="none",
        )
    bx.set(
        title="Lines: implicit   /   Circles: re-solved",
        xlabel="Frequency (Hz)",
        ylabel="Normalized sensitivity  (p/A) ∂A/∂p",
    )
    bx.legend(fontsize=8)
    save(PAPER, "sensitivity", fig)


if __name__ == "__main__":
    main()
