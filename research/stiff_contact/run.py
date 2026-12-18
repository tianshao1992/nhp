"""Petrov 式 (35) 的启动试验 / Change the starting path, keep event integration fixed."""

from dataclasses import replace
from importlib import import_module
from math import tau
from pathlib import Path

import numpy as np

from nhp import HarmonicBalance, LMSolver, NewtonSolver, SolverError
from nhp.discovery import homotopy
from nhp.forces.analytic.fourier import basis, weights
from nhp.forces.auto.gap import contact_intervals
from nhp.tools.Results import write_csv

normal = import_module("examples.2003_friction_interface.cases").normal
OUTPUT = Path(__file__).parent / "results"
OMEGA = 20.0
TOL = 1e-9
STIFFNESS = (2.4e3, 2.4e6, 2.4e8, 2.4e10)


def model(k, derivatives):
    """零间隙、十阶 / Keep the paper example's harmonic and load conventions."""
    p = normal(0, k)
    if p.config.derivatives == derivatives:
        return p
    return HarmonicBalance(p.model, p.fl, p.fn, replace(p.config, derivatives=derivatives))


def check_projection(p, q):
    """区间内独立求积 / Same event windows, different force integral."""
    w = p.scalar(OMEGA)
    windows = contact_intervals(q.reshape(-1, 2)).numpy()
    nodes, gauss = np.polynomial.legendre.leggauss(40)
    coeff = q[0].numpy()
    force = np.zeros_like(coeff)
    for left, right in windows:
        half = (right - left) / 2
        h = basis(left + half * (nodes + 1), p.Nh)
        force += half * (h.T @ (gauss * np.maximum(h @ coeff, 0)))
    force *= p.fn.k * weights(p.Nh)
    linear = (p.matrix(w)[0] @ q[0] - p.forcing(w)[0]).numpy()
    duty = sum(b - a for a, b in windows) / tau
    return duty, np.linalg.norm(linear + force, np.inf)


def trial(k, derivatives="analytic", steps=8):
    """比较两次独立直接校正与增刚路径 / No reuse between the three runs."""
    target = model(k, derivatives)
    rows = []
    for method in (NewtonSolver, LMSolver):
        solver = method(target, max_iter=40, max_err=TOL)
        try:
            solver.solve_w_X(OMEGA)
        except SolverError as failure:
            info = failure.info
        else:
            info = solver.last_info
        rows.append(dict(method=method.__name__, scaled=info.scaled_residual, status=info.message))

    path = []

    def family(t):
        # k(t) = k₀ (k*/k₀)^t. 各段都从上一接受解重新校正。
        return model(5 * (k / 5) ** t, derivatives)

    for t, q, info in homotopy(family, OMEGA, steps=steps, max_iter=40, max_err=TOL):
        path.append(
            dict(t=t, k=5 * (k / 5) ** t, iterations=info.iterations, scaled=info.scaled_residual)
        )
    duty, defect = check_projection(target, q)
    if not defect <= 100 * TOL:
        raise ArithmeticError(f"Gauss quadrature rejects {derivatives} at k={k:g}: {defect:.3g}")
    rows.append(dict(method="homotopy", scaled=info.scaled_residual, status=info.message))
    return rows, path, q, duty, defect


def main():
    attempts, paths, checks = [], [], []
    for k in STIFFNESS:
        reference = None
        for mode in ("analytic", "ad"):
            runs, path, q, duty, defect = trial(k, mode)
            if reference is None:
                reference = q
            error = (reference - q).abs().max().item()
            if error > 1e-8:
                raise ArithmeticError("derivative backends disagree on the final orbit")
            key = dict(derivatives=mode, target=k)
            attempts.extend(key | row for row in runs)
            paths.extend(key | row for row in path)
            checks.append(
                key
                | dict(
                    accepted=len(path),
                    A1=q[0, 2:4].norm().item(),
                    contact_fraction=duty,
                    gauss_inf=defect,
                    error_vs_analytic=error,
                )
            )
            print(
                f"{mode:8} k={k:7.1e}  states={len(path):2}  contact={duty:.6%}  "
                f"Gauss={defect:.3e}  |Δq|∞={error:.2e}"
            )
    write_csv(OUTPUT / "attempts.csv", attempts)
    write_csv(OUTPUT / "paths.csv", paths)
    write_csv(OUTPUT / "checks.csv", checks)
    plot(attempts, checks)


def plot(attempts, checks):
    """只在全部结束后绘图 / Plot verified endpoints after the solves."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.5, 4), layout="constrained")
    a, b = fig.subplots(1, 2)
    for name, label, color in (
        ("NewtonSolver", "Newton from linear response", "#af4216"),
        ("LMSolver", "LM from linear response", "#1c548f"),
        ("homotopy", "Newton with stiffness ramp", "#007c73"),
    ):
        rows = [r for r in attempts if r["derivatives"] == "analytic" and r["method"] == name]
        a.loglog(STIFFNESS, [r["scaled"] for r in rows], "o-", color=color, label=label)
    a.axhline(TOL, color="#708395", ls="--", label="Acceptance tolerance")
    a.legend(frameon=False, fontsize=8)
    a.set(ylabel="Scaled residual at exit", title="A    Same force projection, different starts")
    values = [r["contact_fraction"] * 100 for r in checks if r["derivatives"] == "analytic"]
    b.loglog(STIFFNESS, values, "o-", color="#007c73")
    for k, v in zip(STIFFNESS, values, strict=True):
        offset = (0, -18) if k == STIFFNESS[-1] else (8, 10)
        b.annotate(f"{v:.3g}%", (k, v), xytext=offset, textcoords="offset points", ha="center")
    b.margins(x=0.12, y=0.17)
    b.set(ylabel="Contact duration (% of period)", title="B    Contact at each target stiffness")
    for ax in (a, b):
        ax.set_xlabel("Target contact stiffness")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
    fig.suptitle("Zero gap   /   20 rad/s   /   H = 10   /   analytic derivatives")
    fig.savefig(OUTPUT / "stiffness.png", dpi=155)


if __name__ == "__main__":
    main()
