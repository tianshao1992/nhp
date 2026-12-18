"""对照打靶、奇次 HB 和扇区 HB / Only the two-mode shooting problem has a stability label.

Run python -m papers.2016_periodic_stability.fem after caching the H8 mesh.
Both axes describe joint jumps in µm. All seeds use the same force cosine phase.
"""

from math import pi, tau

import numpy as np
from scipy.optimize import brentq, root

from nhp import Model
from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare
from papers import orbits as time
from papers.disk import problem
from papers.orbits import Cycle, at_preload, folds, orbit, record, verify
from papers.output import COLORS, plot, save, table
from papers.response import solve

PAPER = "2016_periodic_stability"
CASES = ("Sliding", "Small", "Middle", "Large")
ORDERS = (3, 5, 7, 11, 15, 21, 31)


def seed(row, h):
    """x = a cos θ + b sin θ. Keep the phase of each root, including the large branch."""
    pairs = np.zeros((h + 1, 2, 2))
    pairs[1] = [[row["x_cos"], row["y_cos"]], [row["x_sin"], row["y_sin"]]]
    return pairs


def odd_balance(row, h):
    """半波反对称 / q(θ+π) = −q(θ), with one Jenkins memory per opposing joint.

    The other traction is F(q(θ+π)). So [F(θ)−F(θ+π)]/2 retains precisely the
    odd rows of one event integral. The tangent also restricts the input columns.
    """
    if h < 1 or h % 2 != 1:
        raise ValueError("h must be positive and odd")
    q = seed(row, h)
    odd = np.arange(q.size).reshape(q.shape)[1::2].ravel()
    active = np.ix_(odd, odd)
    mass = np.array([time.MT, time.MN])
    omega = tau * np.array([time.FT, time.FN])
    model = Model(
        M=np.diag(mass), C=np.diag(2 * time.ZETA * mass * omega), K=np.diag(mass * omega**2)
    )
    linear = model.harmonics(h + 1).get_A(tau * row["frequency_Hz"])[0].numpy()[active]
    law = Friction((0, 1), time.KT, time.KN, row["preload_N"], time.MU, integration="event")

    def equations(z):
        q.flat[odd] = z
        projected = prepare(law, q, 128)
        residual = linear @ z + projected.force.ravel()[odd]
        residual[:2] -= [time.PT, time.PN]
        return residual, linear + projected.jacobian[active]

    solution = root(equations, q.ravel()[odd], jac=True, tol=1e-11)
    residual, _ = equations(solution.x)
    defect = np.linalg.norm(residual, np.inf)
    if not defect < 1e-10:
        raise ArithmeticError(f"odd HB residual {defect:.3g} N")
    return q, defect


def sector_balance(row, h):
    """H8 扇区凝聚 / Retain mean and even harmonics, 24 modes per ND and static correction."""
    hb = problem(row["preload_N"], h=h)
    hz = row["frequency_Hz"]
    q = solve(hb, hz, hb.coefficients(seed(row, h)))
    residual, _ = hb.equilibrium(q, hb.scalar(tau * hz), False)
    defect = residual.abs().max().item()
    if not defect < 1e-9:
        raise ArithmeticError(f"H8 sector residual {defect:.3g} N")
    return q.numpy().reshape(-1, 2, 2), defect


def align_recontact(row):
    """仅由法向解选时间网格 / Minimize the phase miss at recontact, without using HB.

    One half-period starts with opening. The subsequent reset at θ=d can be
    missed by a fixed grid, affecting the next stick interval. Keep the original
    verification point as a separate reference, and independently re-shoot here.
    """
    o = time.orbit(row["frequency_Hz"], row["separation_rad"])
    n = int(row["steps"]) // 2
    candidates = np.arange(n, 2 * n)
    miss = abs(o.d - np.pi * np.rint(o.d * candidates / np.pi) / candidates)
    i = np.argmin(miss)
    refined = time.record(time.Cycle(o, int(candidates[i])).solve())
    return refined, miss[i]


def compare(rows):
    """Compare first harmonic cosine/sine pairs with the same shooting seed at every order."""
    references = np.array([seed(r, 1)[1] for r in rows])
    if len(rows) != 4 or not np.all(np.diff(np.linalg.norm(references[1:, :, 1], axis=1)) > 0):
        raise ValueError("expected one sliding point and three ordered 3240 Hz solutions")
    results = []
    for i, row in enumerate(rows):
        refined, miss = align_recontact(row)
        target = seed(refined, 1)[1]
        reduced = {}
        for name, orders, solver in (
            ("two_mode", ORDERS, odd_balance),
            ("H8_sector", (5, 7), sector_balance),
        ):
            for h in orders:
                q, defect = solver(row, h)
                first = q[1]
                if i and np.argmin(np.linalg.norm(references[1:] - first, axis=(1, 2))) != i - 1:
                    raise ArithmeticError("lost the selected 3240 Hz solution")
                amplitude = np.linalg.norm(first, axis=0)
                if name == "two_mode":
                    reduced[h] = amplitude
                change = 100 * (amplitude / reduced[h] - 1)
                raw = np.linalg.norm(first - references[i], axis=0)
                aligned = np.linalg.norm(first - target, axis=0)
                results.append(
                    dict(
                        case=CASES[i],
                        frequency_Hz=float(row["frequency_Hz"]),
                        preload_N=row["preload_N"],
                        model=name,
                        h=h,
                        residual_N=defect,
                        x1_um=amplitude[0],
                        y1_um=amplitude[1],
                        x_cos=first[0, 0],
                        x_sin=first[1, 0],
                        y_cos=first[0, 1],
                        y_sin=first[1, 1],
                        shooting_steps=int(row["steps"]),
                        aligned_steps=refined["steps"],
                        aligned_phase_miss_rad=miss,
                        aligned_x1_um=refined["x1_um"],
                        aligned_y1_um=refined["y1_um"],
                        delta_x_raw_um=raw[0],
                        delta_y_raw_um=raw[1],
                        delta_x_aligned_um=aligned[0],
                        delta_y_aligned_um=aligned[1],
                        vs_two_mode_x_percent=change[0],
                        vs_two_mode_y_percent=change[1],
                    )
                )
    return results


def _verification():
    checks, refinement = [], []
    for f, p, low, high in (
        (2800, 0.05, 0.1, 3.1),
        (3240, 0.31, 0.1, 1.5),
        (3240, 0.31, 1.5, 2.5),
        (3240, 0.31, 2.9, 3.1),
    ):
        o = at_preload(f, p, low, high)
        for n in (256, 512, 1024, 2048, 4096, 8192):
            c = Cycle(o, n).solve()
            refinement.append(record(c))
        checks.append(record(c) | verify(c))
    return checks, refinement


def _stability():
    # At fixed preload, separate the branches by the two stationary values of p(d).
    rows = []
    p = 0.31
    lower = brentq(lambda f: folds(f)[1].p - p, 3215, 3225)
    upper = brentq(lambda f: folds(f)[0].p - p, 3240, 3250)
    for f in np.unique(np.r_[np.linspace(lower, upper, 96), np.arange(3220, 3251, 1)]):
        first, last = folds(f)
        nodes = [orbit(f, 1e-5), first, last, orbit(f, pi - 1e-5)]
        for branch, (a, b) in enumerate(zip(nodes, nodes[1:])):
            if abs(a.p - p) < 1e-11:
                o = a
            elif abs(b.p - p) < 1e-11:
                o = b
            elif (a.p - p) * (b.p - p) < 0:
                o = at_preload(f, p, a.d, b.d)
            else:
                continue
            rows.append(dict(sweep="frequency", branch=branch) | record(Cycle(o, 512).solve()))
    first, last = folds(3240)
    for branch, (a, b) in enumerate(((0.01, first.d), (first.d, last.d), (last.d, pi - 0.01))):
        for d in np.linspace(a, b, 90):
            c = Cycle(orbit(3240, d), 512).solve()
            rows.append(dict(sweep="preload", branch=branch) | record(c))
    return rows


def main():
    def values(data, name):
        return np.array([row[name] for row in data])

    checks, refinement = _verification()
    table(PAPER, "verification", checks)
    table(PAPER, "convergence", refinement)
    rows = _stability()
    table(PAPER, "stability", rows)
    fig, (response, radius, pressure) = plot(cols=3, width=13.5)
    fig.suptitle(
        "EO4   /   Periodic orbits with alternating shroud separation   ·   two-mode subspace"
    )
    for branch, label in enumerate(("Small", "Intermediate", "Large")):
        frequency = [r for r in rows if r["branch"] == branch and r["sweep"] == "frequency"]
        preload = [r for r in rows if r["branch"] == branch and r["sweep"] == "preload"]
        hz = values(frequency, "frequency_Hz")
        style = dict(color=COLORS[branch], label=label, lw=2)
        # The stable radii coincide while both normal pairs are complex conjugates.
        if branch == 0:
            style.update(marker="o", ms=4, mfc="white", markevery=10, zorder=4)
        response.plot(hz, values(frequency, "y1_um"), **style)
        radius.plot(hz, values(frequency, "rho"), **style)
        pressure.plot(values(preload, "preload_N"), values(preload, "rho"), **style)
    response.legend(frameon=False)
    response.set(
        xlabel="Frequency (Hz)", ylabel="Normal first harmonic (µm)", title="Preload 0.31 N"
    )
    for ax in (radius, pressure):
        ax.axhline(1, color="#555555", ls="--", lw=1)
        ax.set_ylabel("Largest multiplier modulus")
    radius.set(xlabel="Frequency (Hz)", title="Preload 0.31 N")
    pressure.set(xlabel="Preload (N)", title="Frequency 3240 Hz")
    save(PAPER, "stability", fig)

    results = compare(checks)
    table(PAPER, "crosscheck", results)

    fig, (error, normal, change) = plot(cols=3, width=14)
    fig.suptitle("EO4   /   First-harmonic checks   ·   Stability is evaluated only for two modes")
    for case in CASES:
        reduced = [r for r in results if r["case"] == case and r["model"] == "two_mode"]
        delta = [max(r["delta_x_aligned_um"], r["delta_y_aligned_um"]) for r in reduced]
        (line,) = error.semilogy(ORDERS, delta, ".-", label=case)
        if case == "Large":
            raw = [max(r["delta_x_raw_um"], r["delta_y_raw_um"]) for r in reduced]
            error.semilogy(ORDERS, raw, "--", color=line.get_color(), label="Large, original grid")
    error.set(
        title="Two modes vs. shooting",
        xlabel="Highest odd harmonic",
        xticks=ORDERS,
        ylabel="Max. cosine/sine pair difference (µm)",
    )
    error.legend(frameon=False, fontsize=8)
    pair = [r for r in results if r["h"] == 5]
    sector = [r for r in pair if r["model"] == "H8_sector"]
    index = np.arange(len(CASES))
    for j, name in enumerate(("two_mode", "H8_sector")):
        offset = index + (j - 0.5) * 0.36
        normal.bar(
            offset,
            [r["y1_um"] for r in pair if r["model"] == name],
            width=0.36,
            label=("Two modes", "H8 sector")[j],
        )
        field = ("x", "y")[j]
        change.bar(
            offset,
            [r[f"vs_two_mode_{field}_percent"] for r in sector],
            width=0.36,
            label=("Tangential", "Normal")[j],
        )
    for ax in (normal, change):
        ax.set_xticks(
            index,
            [
                f"{name}\n{row['frequency_Hz']:g} Hz\n{row['preload_N']:g} N"
                for name, row in zip(CASES, checks)
            ],
        )
        ax.legend(frameon=False, fontsize=8)
    normal.set(title="HB5   /   Normal amplitudes", yscale="log", ylabel="Joint jump (µm)")
    change.set(title="HB5   /   Model difference", ylabel="Sector vs. two modes (%)")
    save(PAPER, "crosscheck", fig)


if __name__ == "__main__":
    main()
