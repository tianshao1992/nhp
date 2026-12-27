"""八叶盘非线性网格收敛 / Full-order checks for the first EO4 forced peak."""

import argparse
from math import tau

import numpy as np
from scipy.optimize import brentq

from papers.disk import Joint, geometry, modes, problem
from papers.full_order import Reference, phasor, stationary
from papers.output import plot, save, table
from papers.response import amplitude, contact, locate, peak, peak_derivative, solve, trace

PAPER = "2010_reduced_frf"
P = 2.276475  # N, nominal preload from the original mesh and H3 study


def optimum(hb, hz):
    """Minimize the corrected peak locally, checking both sides after the root solve."""
    seed = hz, solve(hb, hz)

    def evaluate(p):
        nonlocal seed
        model = hb.with_parameters(n0=p)
        seed = peak(model, *seed)
        return peak_derivative(model, *seed, "n0")[1]

    p = brentq(evaluate, 2.1, 2.45, xtol=1e-8)
    derivative = evaluate(p)
    if not abs(derivative) < 1e-6:
        raise ArithmeticError("unresolved peak derivative at minimum")
    f, q = seed
    for offset in (-0.005, 0.005):
        evaluate(p + offset)
        if amplitude(seed[1]) <= amplitude(q):
            raise ArithmeticError("minimum failed two-sided check")
    return dict(p_N=p, Hz=f, axial_um=amplitude(q) / 2, derivative=derivative)


def compare(ref, make, rows, split):
    """Same order, frequency, force law and initial guess for both reductions."""
    hz, h = ref.hz, len(ref.h) - 1
    for p in (0.05, 0.5, P, 10.0):
        base = make(p, h=h)
        seed = solve(base, hz)
        full, q, check = ref.response(base, seed)
        key = dict(split=split, h=h, p_N=p, Hz=hz)
        state = contact(full, q)
        rows["reference"].append(dict(**key, axial_um=amplitude(q) / 2, **state, **check))
        for count in (4, 12, 24, 48):
            for correction in (False, True):
                reduced = make(p, h=h, count=count, corrected=correction)
                y = solve(reduced, hz, seed)
                dy = phasor(y) - phasor(q)
                rows["truncation"].append(
                    dict(
                        **key,
                        modes=count,
                        corrected=correction,
                        axial_error_pct=100 * (amplitude(y) / amplitude(q) - 1),
                        max_complex_error_um=np.max(abs(dy)),
                        loss_error_uJ=contact(reduced, y)["loss_uJ"] - state["loss_uJ"],
                    )
                )


def study(split, solver, rows, *, high=False):
    def make(p, **settings):
        return problem(p, split=split, solver=solver, **settings)

    hb = make(P)
    sector = hb.model.sectors[1]
    dofs = sector.mass.shape[0]
    first = np.sqrt(sector.values[0]) / tau
    print(f"split={split}, {dofs} DOFs/sector, first open mode {first:.4f} Hz", flush=True)
    path = trace(hb, first - 80, first + 205, step=3)
    hz, seed = locate(hb, path)
    for f, q in path:
        rows["branches"].append(dict(split=split, Hz=f, axial_um=amplitude(q) / 2))
    full, f, q, check = stationary(hb, hz, seed, solver)
    df, da = peak_derivative(full, f, q, "n0")
    result = dict(
        split=split,
        sector_dofs=dofs,
        equivalent_dofs=8 * dofs,
        open_Hz=first,
        reduced_Hz=hz,
        reduced_um=amplitude(seed) / 2,
        Hz=f,
        axial_um=amplitude(q) / 2,
        Hz_N=df,
        um_N=da,
        **contact(full, q),
        **check,
    )
    rows["peaks"].append(result)
    print("H3 stationary point", result, flush=True)
    compare(full.model, make, rows, split)
    if high:
        # Rebuild every dynamic stiffness at the H3 peak frequency for H9.
        compare(Reference(make(P, h=9).model, f, solver), make, rows, split)
    for h in (1, 3, 5, 7, 9, 11, 13, 15):
        rows["optimum"].append(dict(split=split, h=h, **optimum(make(P, h=h, count=48), f)))


def draw(rows):
    fig, axes = plot(2, 2, width=12)
    (frf, peaks), (errors, optimums) = axes
    splits = [r["split"] for r in rows["peaks"]]
    for s in splits:
        branch = [r for r in rows["branches"] if r["split"] == s]
        frf.plot([r["Hz"] for r in branch], [r["axial_um"] for r in branch], label=f"s = {s}")
        opt = [r for r in rows["optimum"] if r["split"] == s]
        optimums.plot([r["h"] for r in opt], [r["p_N"] for r in opt], "o-", ms=3, label=f"s = {s}")
    for r in rows["peaks"]:
        frf.plot(r["Hz"], r["axial_um"], "ko", ms=4)
    peaks.plot(splits, [r["Hz"] for r in rows["peaks"]], "o-", label="Frictional peak")
    peaks.plot(splits, [r["open_Hz"] for r in rows["peaks"]], "o-", label="Open eigenfrequency")
    for fix in (False, True):
        chunk = [
            r
            for r in rows["truncation"]
            if r["split"] == splits[-1] and r["corrected"] == fix and r["h"] == 3
        ]
        counts = sorted({r["modes"] for r in chunk})
        errors.semilogy(
            counts,
            [max(r["max_complex_error_um"] for r in chunk if r["modes"] == k) for k in counts],
            "o-",
            label="Static correction" if fix else "Modal only",
        )
    frf.set(
        title="H3   /   24 modes + static term, dots = full FE peaks",
        xlabel="Frequency (Hz)",
        ylabel="Axial amplitude (µm)",
    )
    peaks.set(
        title="Mesh sensitivity   /   H3",
        xticks=splits,
        xlabel="Subdivisions per edge",
        ylabel="Frequency (Hz)",
    )
    errors.set(
        title=f"Finest mesh   /   four loads, H3, s = {splits[-1]}",
        xticks=counts,
        xlabel="Modes per spatial order",
        ylabel="Max. port coefficient error (µm)",
    )
    optimums.set(
        title="Local minimum of forced peak   /   48 modes",
        xlabel="Harmonic order",
        ylabel="Optimal preload (N)",
        xticks=range(1, 16, 2),
    )
    for ax in axes.flat:
        ax.legend(fontsize=8, ncol=2)
    save(PAPER, "mesh", fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-split", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--solver", choices=["scipy", "pardiso"], default="scipy")
    args = parser.parse_args()
    rows = {key: [] for key in ("peaks", "branches", "optimum", "reference", "truncation")}
    for s in range(1, args.max_split + 1):
        study(s, args.solver, rows, high=s in (1, args.max_split))
        for name, data in rows.items():
            table(PAPER, "mesh_" + name, data)
        Joint._blocks.cache_clear()
        modes.cache_clear()
        geometry.cache_clear()
    draw(rows)


if __name__ == "__main__":
    main()
