"""复算 Fig. 2–8 / Run from the project root with python -m examples.2003_friction_interface.run."""

import csv
import re
from argparse import ArgumentParser
from functools import cached_property
from math import tau

import numpy as np
from scipy.optimize import minimize_scalar

from nhp import NewtonSolver

from .cases import CONFIG, HERE, RESULTS, cases, coupled, fixed_frequency, solve_all


def extrema(q):
    """在本地极值处校正相位 / Refine sampled extrema of the Fourier polynomial."""
    z = q[:, :, 0] - 1j * q[:, :, 1]
    h = np.arange(z.shape[1])
    # irfft 的正频率系数要除以 2。The DC term is not doubled.
    bins = z.copy()
    bins[:, 1:] /= 2
    x = np.fft.irfft(bins, n=1024, norm="forward")

    def refine(index):
        phase = index * (tau / 1024)
        for _ in range(3):
            terms = z * np.exp(1j * phase[:, None] * h)
            slope = -terms.imag @ h
            curvature = -terms.real @ (h * h)
            phase -= np.divide(slope, curvature, out=np.zeros_like(slope), where=curvature != 0)
        return (z * np.exp(1j * phase[:, None] * h)).real.sum(axis=1)

    return refine(x.argmin(axis=1)), refine(x.argmax(axis=1))


class Curve:
    """A single observed DOF in continuation order, including folds."""

    def __init__(self, branch, dof):
        self.omega = branch[:, 0]
        self.q = branch[:, 3:].reshape(len(branch), CONFIG.harmonics + 1, 2, -1)[:, :, :, dof]
        self.low, self.high = extrema(self.q)
        self.absolute = np.maximum(-self.low, self.high)

    @cached_property
    def spectrum(self):
        return np.linalg.norm(self.q, axis=2)


def variants(row):
    """首项是用于叠图的约定，保留其他约定供复核。Also retain the alternative inputs."""
    fig, case = row["figure"], row["case"]
    if fig == "8":
        return ["xy_balanced", "xy_printed"]
    first, second = [int(float(v)) for v in re.findall(r"=([^,]+)", case)]
    if case.startswith("g="):
        name = f"g{first}_k{second}"
        return [name, name + "_printed"] if first < 0 and second else [name]
    tags = ("sin", "cos") if fig == "4" else ("cos", "sin")
    return [f"n{first}_a{second}_{tag}" for tag in tags]


def coupled_peak(name, branch, dof, index):
    """Fig. 8 标称频率到小数后两位，故在相邻步之间重新求解。"""
    problem = coupled(name == "xy_balanced")
    solver = NewtonSolver(problem, max_iter=30, max_err=1e-11)

    def objective(w):
        x = solver.solve_w_X(w, X0=branch[index, 3:])
        q = x.numpy().reshape(1, problem.Nh, 2, problem.Nf)[:, :, :, dof]
        lo, hi = extrema(q)
        return -max(-lo[0], hi[0])

    limits = sorted(branch[[index - 1, index + 1], 0])
    result = minimize_scalar(objective, bounds=limits, method="bounded", options={"xatol": 1e-9})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, -result.fun


def comparisons(branches, curves):
    """Compute before comparing. Paper estimates do not initialize the sweeps."""
    with (HERE / "paper.csv").open(encoding="utf8") as source:
        for row in csv.DictReader(source):
            dof = "xy".index(row["dof"])
            for index, name in enumerate(variants(row)):
                curve = curves[name, dof]
                y = curve.absolute
                if row["figure"] == "6":
                    order = int("harmonic 1" in row["case"])
                    y = curve.spectrum[:, order]
                i = y.argmax()
                w, amplitude = curve.omega[i], y[i]
                if row["figure"] == "8":
                    band = (5.5, 8.4) if dof == 0 else (9, 12)
                    i = np.where(
                        (curve.omega >= band[0]) & (curve.omega <= band[1]), y, -np.inf
                    ).argmax()
                    w, amplitude = coupled_peak(name, branches[name], dof, i)
                dw = w - float(row["paper_omega"])
                da = amplitude - float(row["paper_amplitude"])
                ok = abs(dw) <= float(row["omega_read_tolerance"]) and abs(da) <= float(
                    row["amplitude_read_tolerance"]
                )
                yield dict(
                    **row,
                    branch=name,
                    selected=index == 0,
                    omega=w,
                    amplitude=amplitude,
                    delta_omega=dw,
                    delta_amplitude=da,
                    within_tolerance=bool(ok),
                )


def report():
    from .plots import plot_all

    branches = {}
    curves = {}
    with (RESULTS / "curves.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "branch",
                "dof",
                "omega",
                "residual_inf",
                "iterations",
                "min_x",
                "max_x",
                "max_abs_x",
                "dc",
                *[f"H{i}" for i in range(1, CONFIG.harmonics + 1)],
            ]
        )
        for name, problem, _ in cases():
            with np.load(RESULTS / f"{name}.npz") as data:
                b = branches[name] = data["branch"]
            for dof in range(problem.Nf):
                c = curves[name, dof] = Curve(b, dof)
                values = np.column_stack(
                    [b[:, :3], c.low, c.high, c.absolute, c.q[:, 0, 0], c.spectrum[:, 1:]]
                )
                writer.writerows([name, "xy"[dof], *point] for point in values)
    rows = list(comparisons(branches, curves))
    with (RESULTS / "comparison.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    chosen = [r for r in rows if r["selected"]]
    print(
        f"{sum(r['within_tolerance'] for r in chosen)}/{len(chosen)} selected peak readings within tolerance"
    )
    plot_all(curves, chosen)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--report-only", action="store_true", help="Reuse the stored HB branches.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if not args.report_only:
        solve_all(args.jobs)
        with (RESULTS / "iterations.csv").open("w", encoding="utf8", newline="") as fd:
            writer = csv.writer(fd)
            writer.writerow(["case", "omega", "converged", "iterations", "residual_inf", "message"])
            for key, problem, _ in cases():
                if key in ("g5_k120", "n300_a400_sin", "n300_a400_cos"):
                    writer.writerows([key, *row] for row in fixed_frequency(problem))
    report()


if __name__ == "__main__":
    main()
