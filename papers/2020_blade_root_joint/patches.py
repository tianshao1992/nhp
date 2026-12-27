"""叶冠网格、分区和时间收敛 / Two-tangent extension to the EO4 disc."""

import argparse
from math import tau

import numpy as np

from nhp.forces.jenkins import Law
from nhp.harmonic.jenkins import refine_jenkins
from papers.output import table
from papers.shroud import Case, correct, interpolate, recover, sectors, surface

PAPER = "2020_blade_root_joint"
# First open EO4 frequency + 103.376 Hz, rounded to the nearest Hz.
ANCHOR = {1: 2800, 2: 2699, 3: 2676, 5: 2662}


def evaluate(split, hz, face, responses, preload, samples, previous=None):
    """Retry a failed iteration without changing the mesh, order or time grid."""
    law = Law(0.22, 0.10, preload, 0.30, samples)
    info = dict(
        split=split,
        Hz=hz,
        points=len(face.area),
        preload_N=preload,
        H=len(responses) - 1,
        samples=samples,
    )
    failures = []
    attempts = [("stick", 1.0, None)]
    if previous is not None:
        attempts.append(("previous", 1.0, previous.orbit.displacement))
    attempts.extend([("stick", 0.65, None), ("stick", 0.35, None)])
    for seed, mix, initial in attempts:
        try:
            case = Case(face, law, face.solve(responses, law, mix=mix, initial=initial))
        except RuntimeError as error:
            failures.append(f"{seed} {mix}: {error}")
            continue
        row = dict(**info, seed=seed, mix=mix, failures=" | ".join(failures), **case.metrics())
        return case, row
    raise RuntimeError(f"{info}: {failures}")


def settings(split, hz, divisions):
    """Same 2800 Hz, then same detuning. Only the nodal model needs extra time checks."""
    for p in (0.105, 3.0, 4.6):
        yield p, 3, 128
    if hz != ANCHOR[split]:
        return
    for p in (0.12, 0.13, 0.14, 4.4):
        yield p, 3, 128
    if divisions == 0:
        for p in (0.12, 3.0, 4.4):
            for order, samples in ((1, 128), (5, 128), (3, 64), (3, 256), (3, 512)):
                yield p, order, samples
        if split == 1:
            for samples in (64, 128, 256, 512, 1024, 2048):
                yield 4.92, 3, samples


def compare(split, frames, w, x, hz, responses, solver):
    cases, rows, local = [], [], []
    for divisions in (1, 2, 4, 8, 0):
        if divisions > 3 * split:
            continue
        surf = surface(x, w, divisions)
        for p, h, samples in settings(split, hz, divisions):
            c, row = evaluate(split, hz, surf, responses[: h + 1], p, samples)
            cases.append(c)
            rows.append(row)
            print(hz, len(surf.area), p, h, samples, row["mix"], row["axial_um"], flush=True)
    verified = recover(frames, hz, cases, solver, responses=responses)
    for row, (c, check) in zip(rows, verified, strict=True):
        row.update(c.metrics())
        row.update(check)
        if row["points"] == len(w) and row["H"] == 3 and row["samples"] == 128:
            for i, point in enumerate(x):
                local.append(
                    dict(
                        split=split,
                        Hz=hz,
                        preload_N=c.law.preload,
                        point=i,
                        z_mm=point[2] * 1e3,
                        r_mm=np.linalg.norm(point[:2]) * 1e3,
                        area=w[i],
                        open_time=c.orbit.opened[i],
                        slip=int(c.orbit.slipped[i]),
                        work_uJ=c.orbit.work[i],
                    )
                )
    name = f"patches_{split}_{hz}"
    table(PAPER, name, rows)
    table(PAPER, name + "_face", local)
    return rows, local


def sweep(split, frames, w, x, responses, modes, solver):
    """3 N, two spatial limits. Verify the nodal grid maximum and both neighbors."""
    ref = ANCHOR[split]
    base = responses[:4]
    rows, checked = [], []
    for divisions in (1, 0):
        face = surface(x, w, divisions)
        curve = {}
        for hz in range(ref - 8, ref + 21, 2):
            matrices = interpolate(base, modes, ref, hz)
            case, row = evaluate(split, hz, face, matrices, 3.0, 128, curve.get(hz - 2))
            rows.append(row)
            curve[hz] = case
        peak = max(curve, key=lambda f: abs(curve[f].axial))
        if peak in (min(curve), max(curve)):
            raise ArithmeticError("Frequency window does not bracket an interior maximum")
        print("Grid maximum", split, len(face.area), peak, abs(curve[peak].axial), flush=True)
        if divisions:
            continue
        for f in (peak - 2, peak, peak + 2):
            matrices = interpolate(base, modes, ref, f)
            c, history = correct(frames, f, matrices, curve[f], solver)
            [(c, checks)] = recover(frames, f, [c], solver)
            row = dict(
                split=split,
                Hz=f,
                predicted_um=abs(curve[f].axial),
                movement_um=abs(c.axial - curve[f].axial),
                initial_um=history[0],
                final_um=history[-1],
                updates=len(history) - 1,
                **c.metrics(),
                **checks,
            )
            checked.append(row)
            print("Full field", row, flush=True)
    if checked[1]["axial_um"] <= max(checked[0]["axial_um"], checked[2]["axial_um"]):
        raise ArithmeticError("Full FE check changed the sampled maximum")
    name = f"patches_{split}_sweep"
    table(PAPER, name, rows)
    table(PAPER, name + "_checks", checked)
    return rows, checked


def draw(split, rows, local, curve, checked):
    """用对偶单元的实际宽度显示边界 / Half-width boundary cells on the face."""
    from papers.output import plot, save

    ref = ANCHOR[split]
    n = 3 * split + 1
    fig, ((ax, loss), panels) = plot(2, 2)
    fig.suptitle(f"EO4    /    {n * n} shroud pairs    /    H = 3, 128 intervals", size=15)
    for count, label in [(1, "One joint"), (n * n, "Nodal")]:
        line = [r for r in curve if r["points"] == count]
        ax.plot([r["Hz"] for r in line], [r["axial_um"] for r in line], "o-", ms=3, label=label)
    ax.scatter(
        [r["Hz"] for r in checked],
        [r["axial_um"] for r in checked],
        s=60,
        edgecolor="#118577",
        facecolor="none",
        lw=1.6,
        label="Full FE check",
        zorder=5,
    )
    ax.set(
        title="3 N    /    Sampled response", xlabel="Frequency (Hz)", ylabel="Axial amplitude (µm)"
    )
    ax.legend(frameon=False, fontsize=9)
    group = [r for r in rows if r["preload_N"] == 4.4 and r["H"] == 3 and r["samples"] == 128]
    bars = loss.bar(
        [str(int(r["points"])) for r in group],
        [max(0, r["work_uJ"]) for r in group],
        color="#117f75",
        width=0.62,
    )
    loss.bar_label(bars, fmt="%.3f", padding=3)
    loss.margins(y=0.16)
    loss.set(
        title=f"4.4 N    /    {ref} Hz",
        xlabel="Number of patches or nodal pairs",
        ylabel="Friction loss per cycle (µJ)",
    )
    for ax, p, key, title, cmap in zip(
        panels,
        (0.12, 4.4),
        ("open_time", "work_uJ"),
        ("Open fraction (%)", "Loss per unit area (nJ/mm²)"),
        ("Blues", "YlOrRd"),
    ):
        face = [r for r in local if r["preload_N"] == p]
        values = np.zeros((n, n))
        for r in face:
            i, j = round((r["r_mm"] - 45) * (n - 1) / 5), round(r["z_mm"] * (n - 1) / 5)
            values[i, j] = r[key] * 100 if p == 0.12 else 1000 * max(r[key], 0) / (25 * r["area"])
        edges = np.clip((np.arange(n + 1) - 0.5) * 5 / (n - 1), 0, 5)
        ax.grid(False)
        mesh = ax.pcolormesh(
            edges,
            edges + 45,
            values,
            cmap=cmap,
            vmin=0,
            vmax=values.max() or 1,
            edgecolors="white",
            linewidth=0.3,
        )
        ax.set(
            aspect="equal",
            xlabel="Axial position (mm)",
            ylabel="Radius (mm)",
            title=f"{p:g} N    /    {ref} Hz    /    {title}",
        )
        fig.colorbar(mesh, ax=ax, shrink=0.8)
    save(PAPER, f"patches_{split}", fig)


def phase_study(split, w, x, responses):
    """Independent tangential refinements at fixed H3, starting from 64 steps."""
    face = surface(x, w, 0)
    g, free = face.project(responses[:4])
    rows = []
    for p in (4.92,) if split == 1 else (4.4, 3.0, 0.12):
        law = Law(0.22, 0.10, p, 0.3, 64)
        history = refine_jenkins(g, free, w, law, max_samples=32768 if split == 1 else 2048)
        for check in history:
            c = Case(face, check.law, check.orbit)
            rows.append(
                dict(
                    split=split,
                    Hz=ANCHOR[split],
                    preload_N=p,
                    samples=check.law.samples,
                    agreements=check.agreements,
                    passed=check.passed,
                    **c.metrics(),
                )
            )
        print("Time grid", p, history[-1].law.samples, history[-1].passed, flush=True)
    table(PAPER, f"patches_{split}_time", rows)
    return rows


def run(split, solver):
    frames, w, x = sectors(split)
    modes = [frame.modes(solver) for frame in frames]
    ref = ANCHOR[split]
    print(
        f"s={split}, {len(w)} pairs, {frames[0].mass.shape[0]} DOFs, f1={np.sqrt(modes[1][0][0]) / tau:g} Hz"
    )
    static = frames[0].direct(0, solver)
    for hz in dict.fromkeys((ref, 2800)):
        order = 5 if hz == ref else 3
        responses = [static]
        for h in range(1, order + 1):
            responses.append(frames[h % 2].direct(hz * tau * h, solver))
        rows, local = compare(split, frames, w, x, hz, responses, solver)
        if hz == ref:
            phase_study(split, w, x, responses)
            curve, checks = sweep(split, frames, w, x, responses, modes, solver)
            draw(split, rows, local, curve, checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", nargs="+", type=int, choices=tuple(ANCHOR), default=[1])
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    args = parser.parse_args()
    for split in args.split:
        run(split, args.solver)
