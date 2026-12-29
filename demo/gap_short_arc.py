"""Compare one- and multi-harmonic grazing reactions with a 70-digit integral.

Run python -m demo.gap_short_arc from the repository root. The measured
quantities are projections on a prescribed orbit, not a forced-response solve.
"""

import argparse
import csv
import math
from pathlib import Path

import mpmath as mp
import torch

from nhp.forces import Gap
from nhp.forces.projection import projection_for

EXPONENTS = (18, 35, 48, 53)
RATIOS = (-0.5, 0.0, 0.5)
METRICS = ("force", "duty", "tangent", "curvature")


def reference(gap, second):
    """Integrate over the actual active segment of cos(t) + second*cos(2t)."""
    g, e = mp.mpf(gap), mp.mpf(second)
    # Solve 2e cos(t)^2 + cos(t) - (g+e) = 0 without subtractive loss.
    c = 2 * (g + e) / (1 + mp.sqrt(1 + 8 * e * (g + e)))
    alpha = mp.acos(c)
    force = (
        2 * mp.quad(lambda t: (mp.cos(t) + e * mp.cos(2 * t) - g) * mp.cos(t), [0, alpha]) / mp.pi
    )
    tangent = (alpha + mp.sin(alpha) * c) / mp.pi
    slope = mp.sin(alpha) + 2 * e * mp.sin(2 * alpha)
    return force, alpha / mp.pi, tangent, 2 * c**3 / (mp.pi * slope)


def measure(gap, second, h, backend):
    q = torch.zeros((1, 2 * (h + 1)), dtype=torch.float64)
    q[0, 2] = 1.0
    if h >= 2:
        q[0, 4] = second
    law = Gap([0], gap, 1.0, integration="event")
    aft = projection_for(backend)(h + 1, 32, 1, law)
    aft.process(q)
    direction = torch.zeros_like(q)
    direction[0, 2] = 1.0
    j = aft.get_jacobian()[0]
    dj = aft.get_jacobian(vec2=direction)[0]
    return [v.item() for v in (aft.get_vector()[0, 2], j[0, 0], j[2, 2], dj[2, 2])]


def run():
    rows = []
    with mp.workdps(70):
        for n in EXPONENTS:
            delta = 2.0**-n
            gap = 1 - delta
            for ratio in RATIOS:
                second = ratio * delta
                expected = reference(gap, second)
                for h in (1, 2, 4) if second == 0 else (2, 4):
                    for backend in ("analytic", "ad"):
                        measured = measure(gap, second, h, backend)
                        row = dict(n=n, ratio=ratio, H=h, backend=backend)
                        for key, ref, value in zip(METRICS, expected, measured, strict=True):
                            row[key] = value
                            row[key + "_ref"] = float(ref)
                            row[key + "_rel"] = float(abs(mp.mpf(value) / ref - 1))
                        rows.append(row)
    return rows


def read_baseline(path, current):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    # Avoid accidental pairings across different inputs or test inventories.
    for old, new in zip(rows, current, strict=True):
        for key, value in new.items():
            old[key] = type(value)(old[key])
            matched = key in ("n", "ratio", "H", "backend") or key.endswith("_ref")
            if matched and old[key] != value:
                raise ValueError(f"Baseline mismatch in {key}: {old[key]} vs {value}")
    return rows


def plot(path, rows, baseline=None):
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FixedLocator

    mpl.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#9aabb7",
            "axes.labelcolor": "#233c52",
            "text.color": "#18354b",
            "xtick.color": "#334d5c",
            "ytick.color": "#334d5c",
            "svg.hashsalt": "nhp-short-arc",
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.9))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.28, top=0.77, wspace=0.25)
    fig.text(0.033, 0.92, "Grazing contact  /  one prescribed orbit", fontsize=18, weight="bold")
    fig.text(
        0.033,
        0.855,
        "Unit stiffness    ·    gap = 1 − δ    ·    δ = 2⁻ⁿ    ·    x(t) = cos(t) + ε cos(2t)",
        color="#4c6170",
    )
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e9ef", linewidth=0.8)
        ax.tick_params(axis="both", length=0, pad=7)
    series = [(baseline, "Before", "#a3432a", "#e89a4e")] if baseline else []
    series.append((rows, "Current", "#163d69", "#08877b"))
    size = 2 * len(series)
    width = 0.78 / size
    index = 0
    worst = 0.0
    negative = False
    for data, name, analytic, ad in series:
        for backend, color in (("analytic", analytic), ("ad", ad)):
            label = name + ("  ·  analytic" if backend == "analytic" else "  ·  AD")
            subset = [r for r in data if r["backend"] == backend and r["H"] > 1]
            peaks = [max(r["force_rel"] for r in subset if r["n"] == n) for n in EXPONENTS]
            worst = max(worst, *peaks)
            analytic_line = backend == "analytic"
            left.semilogy(
                EXPONENTS,
                peaks,
                "o-" if analytic_line else "s--",
                color=color,
                label=label,
                linewidth=2,
                markersize=8 if analytic_line else 4,
                markerfacecolor="none" if analytic_line else color,
            )
            samples = [r for r in subset if r["H"] == 4 and r["n"] == 53]
            values = [r["force"] / r["force_ref"] for r in samples]
            negative = negative or min(values) < 0
            positions = [i + width * (index - (size - 1) / 2) for i in range(len(RATIOS))]
            right.bar(positions, values, width=width * 0.9, color=color, label=label)
            for pos, value in zip(positions, values, strict=True):
                if data is baseline or abs(value - 1) > 0.01:
                    right.text(
                        pos,
                        value + math.copysign(0.105, value),
                        f"{value:.3f}" if abs(value - 1) < 0.01 else f"{value:.2f}",
                        color="#7b321f" if analytic_line else "#934417",
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.25),
                        ha="center",
                        va="center",
                        fontsize=9,
                    )
            index += 1
    left.set_title("A   Worst relative error in F₁   ·   H = 2, 4", loc="left", fontsize=12)
    left.set_xticks(EXPONENTS)
    left.set_xlabel("Exponent n")
    left.set_ylim(1e-17, 1e2 if worst > 1e-12 else 1e-12)
    left.yaxis.set_major_locator(
        FixedLocator([10.0**k for k in (range(-16, 1, 4) if worst > 1e-12 else range(-17, -11))])
    )
    right.set_title("B   Signed F₁ / reference   ·   n = 53, H = 4", loc="left", fontsize=12)
    right.set_xticks(range(3), ["−1/2", "0", "+1/2"])
    right.set_xlabel("Second harmonic  ε / δ")
    right.set_ylim(-1.32 if negative else -0.06, 1.25)
    right.axhline(0, color="#788898", linewidth=0.8)
    right.axhline(1, color="#617181", linewidth=0.9, linestyle=":")
    handles, labels = right.get_legend_handles_labels()
    fig.legend(
        handles, labels, ncol=size, loc="lower center", bbox_to_anchor=(0.5, 0.035), frameon=False
    )
    fig.savefig(path, metadata={"Date": None})
    # Keep generated path commands readable in a text diff.
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    Path(path).write_text(
        "\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n"
    )
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo/results/gap_short_arc"),
        help="Directory for short_arc.csv and short_arc.svg",
    )
    parser.add_argument("--baseline", type=Path, help="Optional short_arc.csv from an earlier run")
    args = parser.parse_args()
    csv_path = args.output / "short_arc.csv"
    if args.baseline and args.baseline.resolve() == csv_path.resolve():
        parser.error("Use a separate output directory for the comparison")
    torch.set_num_threads(1)
    rows = run()
    baseline = read_baseline(args.baseline, rows) if args.baseline else None
    args.output.mkdir(exist_ok=True, parents=True)
    with csv_path.open("w", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(args.output / "short_arc.svg", rows, baseline)
    for h in (1, 2, 4):
        subset = [r for r in rows if r["H"] == h]
        print(
            f"H={h}, {len(subset)} cases, max relative errors",
            {key: max(r[key + "_rel"] for r in subset) for key in METRICS},
        )
    if any(
        not math.isfinite(r[k + "_rel"]) or r[k + "_rel"] > 1e-11 for r in rows for k in METRICS
    ):
        raise SystemExit("A relative error exceeded 1e-11. See the saved rows.")


if __name__ == "__main__":
    main()
