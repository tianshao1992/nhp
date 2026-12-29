"""Petrov GT2019-90628, Figs. 6–11. Run as a module from the checkout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import root

from nhp import Model
from nhp.forces import drifting_slider
from nhp.forces.analytic.fourier import basis

RESULTS = Path(__file__).with_name("results")


class _FullSliding(Exception):
    """Stop MINPACK before roundoff-only steps on a certified full-slip root."""


def _one_way(relative, drift):
    """Sufficient bound for constant-sign sliding, excluding grazing."""
    h = np.arange(1, relative.size // 2)
    bound = h @ np.hypot(relative[2::2], relative[3::2])
    return abs(drift) > bound + 32 * np.finfo(float).eps * max(bound, abs(drift))


def sweep(speed, motion=0, H=10, odd=False, step=0.05, cosine=False, excitation=100, damping=0.4):
    """Solve only the retained Fourier equations. Frequencies in rad/s."""
    system = Model(M=1, C=damping, K=40).harmonics(H + 1)
    keep = np.r_[0, [j for j in range(2, 2 * H + 2) if not odd or j // 2 % 2]]
    wave = basis(np.arange(4096) * (2 * np.pi / 4096), H + 1)
    q = np.zeros(2 * H + 2)
    load = q.copy()
    load[2 if cosine else 3] = excitation
    rows = []
    for w in np.linspace(20, 2, round(18 / step) + 1):
        A = system.get_A(w)[0].numpy()

        def equilibrium(x, stop=False):
            q[keep] = x
            relative = q.copy()
            relative[2] += motion
            force, tangent = drifting_slider(relative, speed / w, 100.0, 240.0)
            residual = (A @ q + force - load)[keep]
            if (
                stop
                and speed
                and np.linalg.norm(residual, np.inf) < 1e-11
                and _one_way(relative, speed / w)
            ):
                raise _FullSliding
            return residual, (A + tangent)[np.ix_(keep, keep)]

        # At a constant sliding force, MINPACK may take nonfinite steps
        # after reaching roundoff. Re-evaluate the finite trial independently.
        try:
            point = root(equilibrium, q[keep], args=(True,), jac=True, tol=1e-10).x
        except _FullSliding:
            point = q[keep]
        residual = np.linalg.norm(equilibrium(point)[0], np.inf)
        if not residual < 1e-6:
            raise RuntimeError((speed, motion, H, odd, w, residual))
        x = wave @ q - q[0]
        rows.append((w, np.max(abs(x)), q[0], residual, x.max(), x.min(), *q[2:]))
    return np.asarray(rows[::-1])


# 图 6–10 共用 v=10, H=10 的一次求解。cos 仅用于诊断相位约定。
SPEEDS = (0, 1, 10, 20, 50, 100, 250)
MOVING = (1, 5, 10, 20, 50, 100)
BASE = (0.1, 0.5, 1, 5, 10)
CASES = {f"v{v}": dict(speed=v) for v in SPEEDS}
CASES.update({f"moving{v}": dict(speed=v, motion=2) for v in MOVING})
CASES.update(H3=dict(speed=10, H=3), H7=dict(speed=10, H=7), odd=dict(speed=10, odd=True))
CASES.update({f"base{a}": dict(speed=0, motion=a, excitation=0) for a in BASE})

# 诊断假设，依据无摩擦峰高和小振幅全粘极限独立估计阻尼。
C_ALT = 0.1 * np.sqrt(40)
for name, case in list(CASES.items()):
    CASES["check_" + name] = dict(case, damping=C_ALT, cosine=name.startswith("moving"))
CASES.update({f"cos{v}": dict(speed=v, motion=2, cosine=True) for v in MOVING})


def calculate(name):
    data = sweep(**CASES[name])
    harmonics = (data.shape[1] - 6) // 2
    columns = ",".join(f"a{h},b{h}" for h in range(1, harmonics + 1))
    np.savetxt(
        RESULTS / f"{name}.csv",
        data,
        delimiter=",",
        header=f"omega,amplitude,mean,residual,max_dynamic,min_dynamic,{columns}",
        comments="",
    )
    print(name, "max residual", data[:, 3].max(), flush=True)


# 手工估读作者稿的峰顶。图 8 有两个局部峰。No fitted target data.
READINGS = [
    (8, "v10", 3.95, 4.15),
    (8, "v10", 9.35, 3.35),
    (8, "odd", 3.25, 3.27),
    (9, "moving1", 10.9, 4.1),
    (9, "moving50", 7.0, 9.5),
    (9, "moving100", 6.5, 17.2),
    (11, "base0.1", 11.8, 1.3),
    (11, "base0.5", 11.2, 2.9),
    (11, "base1", 10.6, 3.4),
    (11, "base5", 8.7, 7.7),
    (11, "base10", 7.9, 12.7),
]


def report():
    import matplotlib.pyplot as plt

    curves = {key: np.loadtxt(RESULTS / f"{key}.csv", skiprows=1, delimiter=",") for key in CASES}
    w = curves["v10"][:, 0]
    comparisons = ["figure,case,interpretation,paper_w,paper_A,w,A,delta_w,delta_A"]
    for fig, key, w_ref, a_ref in READINGS:
        for prefix, tag in (("", "printed"), ("check_", "diagnostic")):
            d = curves[prefix + key]
            window = (w < 6) if w_ref < 6 else (w >= 6)
            col = -d[:, 5] if prefix else d[:, 1]
            peak = np.argmax(np.where(window, col, -np.inf))
            wp, ap = w[peak], col[peak]
            comparisons.append(
                f"{fig},{key},{tag},{w_ref},{a_ref},{wp:.2f},{ap:.6f},"
                f"{wp - w_ref:.3f},{ap - a_ref:.6f}"
            )
    (RESULTS / "comparison.csv").write_text("\n".join(comparisons) + "\n", encoding="utf8")
    labels = {f"v{v}": f"v = {v}" for v in SPEEDS}
    moving = {f"moving{v}": f"v = {v}" for v in MOVING}
    truncation = {"H3": "H = 3", "H7": "H = 7", "v10": "H = 10", "odd": "DC + odd"}
    base = {f"base{a}": f"B = {a}" for a in BASE}
    for number, group in enumerate([labels, labels, truncation, moving, moving, base], 6):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
        dc = number in (7, 10)
        for ax, prefix, title in zip(
            axes, ("", "check_"), ("Printed parameters", "Diagnostic assumptions")
        ):
            for key, label in group.items():
                d = curves[prefix + key]
                value = d[:, 2] if dc else (-d[:, 5] if prefix else d[:, 1])
                ax.plot(w, value, label=label, lw=1.45)
                refs = [(x, y) for i, k, x, y in READINGS if i == number and k == key]
                if refs:
                    ax.scatter(
                        *zip(*refs), marker="o", s=38, facecolors="none", edgecolors="k", zorder=5
                    )
            if number in (6, 7):
                c = C_ALT if prefix else 0.4
                linear = 100 / np.hypot(40 - w * w, c * w)
                ax.plot(w, np.zeros_like(w) if dc else linear, "k--", lw=0.9, label="No friction")
            ax.set(
                xlabel="ω (rad/s)",
                ylabel="Mean" if dc else "Dynamic displacement",
                title=title,
                xlim=(2, 20),
            )
            ax.legend(fontsize=8, ncol=2, frameon=False)
            ax.grid(alpha=0.22)
        fig.savefig(RESULTS / f"fig{number:02}.png", dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained")
    for ax, v in zip(axes, (50, 100)):
        for name, label in [
            (f"moving{v}", "sin, c=0.4"),
            (f"cos{v}", "cos, c=0.4"),
            (f"check_moving{v}", "cos, c=0.6325"),
        ]:
            d = curves[name]
            ax.plot(w, d[:, 1], label=label)
        ax.set(xlabel="ω (rad/s)", ylabel="max |x − mean|", title=f"v = {v}", xlim=(4, 10))
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    fig.savefig(RESULTS / "phase.png", dpi=150)
    plt.close(fig)


def main(workers=3):
    RESULTS.mkdir(exist_ok=True)
    if workers == 1:
        for name in CASES:
            calculate(name)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(calculate, CASES))
    report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, help="Use 1 for a serial sweep")
    main(parser.parse_args().workers)
