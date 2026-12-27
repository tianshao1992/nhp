"""正预压下的多解与折叠 / Track frequency folds, without assigning Floquet stability."""

import argparse
from math import tau

import numpy as np
import torch

from nhp.continuation import correct_fold, turn_gradient
from papers.disk import Joint, geometry, modes, problem
from papers.full_order import Reference, phasor
from papers.output import plot, save, table
from papers.response import amplitude, contact, crossings, trace

PAPER = "2018_instability_boundary"
P = 0.31


def fold(hb, p, f, seed):
    """Simple fold and d(fold frequency)/d(preload) from the bordered adjoint."""
    law = hb.with_parameters(n0=p)
    w, x = correct_fold(law, tau * f, seed)
    q = law.coefficients(x)
    r, j = law.equilibrium(
        q, law.scalar(w), True, parameter=("n0", law.scalar(p)), frequency=True, vary_parameter=True
    )
    j = j[0]
    u, s, v = torch.linalg.svd(j[:, :-2])
    tangent = torch.cat((v[-1], v.new_zeros(1)))
    gradient = turn_gradient(j[:, :-1], tangent, j[:, -1:]).item() / tau
    # 简单折点需要横截性与非零二次项 / Detect a degenerate turning point.
    hessian = law.aft.get_jacobian(vec2=v[-1:])[0].detach()
    quadratic = (u[:, -1] @ hessian @ v[-1]).item()
    transverse = (u[:, -1] @ j[:, -2]).item()
    if not (
        r.abs().max() < 1e-8
        and s[-1] < 1e-8 < s[-2]
        and abs(quadratic) > 1e-9
        and abs(transverse) > 1e-9
    ):
        raise ArithmeticError("ambiguous fold")
    return q, dict(
        p_N=p,
        Hz=w / tau,
        normal_um=amplitude(q, 1),
        Hz_N=gradient,
        residual_N=r.abs().max().item(),
        singular=s[-1].item(),
        next_singular=s[-2].item(),
        curvature_sign=np.sign(-quadratic / transverse),
    )


def boundaries(hb, path):
    freq = np.array([f for f, _ in path])
    idx = np.flatnonzero(np.diff(np.sign(np.diff(freq)))) + 1
    if len(idx) != 2:
        raise ArithmeticError(f"expected two sampled turns, found {len(idx)}")
    for i, side in zip(idx, ("upper", "lower")):
        q, center = fold(hb, P, *path[i])
        if center["curvature_sign"] != (-1 if side == "upper" else 1):
            raise ArithmeticError("wrong side of the turning pair")
        df = 1e-5
        a, b = [fold(hb, P + sign * df, center["Hz"], q)[1] for sign in (-1, 1)]
        numerical = (b["Hz"] - a["Hz"]) / (2 * df)
        np.testing.assert_allclose(center["Hz_N"], numerical, rtol=2e-5, atol=1e-4)
        yield dict(side=side, **center)
        for sign in (-1, 1):
            f, x = center["Hz"], q
            for j in range(1, 9):
                x, row = fold(hb, P + sign * j * 0.005, f, x)
                if row["curvature_sign"] != center["curvature_sign"]:
                    raise ArithmeticError("switched fold")
                f = row["Hz"]
                yield dict(side=side, **row)


def study(split, solver, rows):
    hb = problem(P, h=7, count=48, split=split, solver=solver)
    fn = np.sqrt(hb.model.lam[1, 1]) / tau
    branch = trace(hb, fn - 45, fn + 475, step=1.3)
    for f, q in branch:
        rows["path"].append(dict(split=split, Hz=f, normal_um=amplitude(q, 1)))
    turns = list(boundaries(hb, branch))
    upper = {r["p_N"]: r["Hz"] for r in turns if r["side"] == "upper"}
    if any(r["Hz"] >= upper[r["p_N"]] for r in turns if r["side"] == "lower"):
        raise ArithmeticError("overlapping or reversed fold pair")
    rows["turns"].extend(dict(split=split, **r) for r in turns)
    frequencies = [r["Hz"] for r in turns if r["p_N"] == P]
    target = np.mean(frequencies)
    seeds = crossings(hb, branch, target)
    print(split, frequencies, target, [amplitude(q, 1) for q in seeds], flush=True)
    if len(seeds) != 3:
        raise ArithmeticError("expected three corrected crossings")
    ref = Reference(hb.model, target, solver)
    previous = 0.0
    for rank, seed in enumerate(seeds, 1):
        full, q, check = ref.response(hb, seed)
        delta = np.max(abs(phasor(q) - phasor(seed)))
        if not (amplitude(q, 1) > previous + 0.1 and delta < 0.05):
            raise ArithmeticError("lost a distinct branch in the FE check")
        previous = amplitude(q, 1)
        rows["roots"].append(
            dict(
                split=split,
                Hz=target,
                rank=rank,
                normal_um=previous,
                rom_error_um=delta,
                **contact(full, q),
                **check,
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=int, nargs="+", choices=range(1, 6), default=[1, 2])
    parser.add_argument("--solver", choices=["scipy", "pardiso"], default="scipy")
    args = parser.parse_args()
    fig, (frf, region) = plot()
    rows = {key: [] for key in ("path", "turns", "roots")}
    for s in dict.fromkeys(args.split):
        study(s, args.solver, rows)
        for name, data in rows.items():
            table(PAPER, "mesh_" + name, data)
        branch = [r for r in rows["path"] if r["split"] == s]
        points = [r for r in rows["roots"] if r["split"] == s]
        (line,) = frf.plot(
            [r["Hz"] for r in branch], [r["normal_um"] for r in branch], label=f"s = {s}"
        )
        c = line.get_color()
        frf.scatter(
            [r["Hz"] for r in points],
            [r["normal_um"] for r in points],
            color=c,
            s=35,
            edgecolors="white",
            zorder=4,
        )
        for side in ("lower", "upper"):
            turns = sorted(
                (r for r in rows["turns"] if r["split"] == s and r["side"] == side),
                key=lambda r: r["p_N"],
            )
            region.plot([r["Hz"] for r in turns], [r["p_N"] for r in turns], color=c)
        Joint._blocks.cache_clear()
        modes.cache_clear()
        geometry.cache_clear()
    frf.set(
        title="EO4, 0.31 N   /   dots = full FE checks",
        xlabel="Frequency (Hz)",
        ylabel="Normal jump (µm)",
        yscale="log",
    )
    frf.legend()
    region.set(
        title="H7, 48 modes   /   fold pairs", xlabel="Fold frequency (Hz)", ylabel="Preload (N)"
    )
    region.axhline(P, color="grey", ls="--")
    save(PAPER, "mesh_folds", fig)


if __name__ == "__main__":
    main()
