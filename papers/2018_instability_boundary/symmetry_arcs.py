"""定频校正失败后 / Distinguish a frequency fold from a lost split orbit.

Use a Taylor expansion of the receptance only for local arc predictors.
Every reported physical solution is re-evaluated with fresh sparse FE solves.
"""

from math import tau

import numpy as np
import torch
from scipy.optimize import brentq

from nhp.continuation import ArcLengthSolver, refine_turn
from nhp.forces import Gap
from nhp.forces.analytic.fourier import basis
from nhp.forces.analytic.gap import prepare
from nhp.forces.events import find_crossings
from papers.disk import ALPHA, BETA
from papers.response import turning_phases

from .bloch import KN, PAPER, normal_modes
from .full_symmetry import (
    F,
    FullRing,
    P,
    alternating,
    balance,
    corrected,
    differences,
    hill,
    physical,
    project,
    tangent,
)
from .symmetry import study


def pack(x):
    return np.stack((x.real, -x.imag), axis=1).ravel()


def unpack(x):
    a, b = x.reshape(-1, 2, 8).transpose(1, 0, 2)
    # A numerical null vector can pick up roundoff on the dummy sine(0) entries.
    if max(abs(b[0])) > 1e-9:
        raise ValueError("nonzero sine component at DC")
    data = a - 1j * b
    data[0] = a[0]
    return data


def derivative(full):
    """dG_k/df=−U_{−k}ᵀ Z'_k U_k, using transpose reciprocity, not a Hermitian product."""
    g = np.zeros_like(full.gains)
    for k, s in enumerate(full.sectors):
        for h in range(1, len(g)):
            w = tau * h * full.frequency
            U = full.fields[k][h]
            v = full.fields[-k][h, :, 0]
            dZ = tau * h * ((-2 * w + 1j * ALPHA) * (s.mass @ U) + 1j * BETA * (s.stiffness @ U))
            g[h, k] = -1e6 * v @ dZ[:, 0]
            if k == 4 and h == 1:
                drive = -1e6 * v @ dZ[:, 1]
    return physical(g, drive)


def contact_state(x):
    """开闭诊断 / Count transverse switches and test inactive extrema for grazing."""
    speed = clearance = np.inf
    persistent = 0
    for channel in x.T:
        q = np.stack((channel.real, -channel.imag), axis=1)
        q[0, 0] += P / KN
        phase, moving, closed = find_crossings(q)
        cuts = phase[:-1][moving[:-1]]
        if len(cuts):
            speed = min(speed, min(abs(basis(cuts, len(x), order=1) @ q.ravel())))
        elif np.all(closed):
            persistent += 1
        extrema = turning_phases(q)
        clearance = min(clearance, min(abs(basis(extrema, len(x)) @ q.ravel())))
    if not (1e-6 < speed < np.inf and clearance > 1e-8):
        raise ArithmeticError("unresolved or tangential contact switch")
    return dict(speed_um_rad=speed, closed_joints=persistent)


def frequency_edges(order):
    """Bracket the transverse +1 crossing and approach it from two split orbits."""

    def determinant(f):
        full = FullRing(f, order)
        return alternating(full, P, full.free)[0]

    for a, b in ((3115, 3120), (3155, 3160)):
        f = brentq(determinant, a, b, xtol=1e-8)
        full = FullRing(f, order)
        det, x, r = alternating(full, P, full.free)
        A = hill(1e6 * full.gains[:, 2], tangent(x[:, 0], P))
        _, values, vh = np.linalg.svd(A)
        if values[-1] > 1e-8 or values[-2] < 1e-4:
            raise ArithmeticError("unresolved transverse crossing")
        row = dict(H=order, Hz=f, det=det, **contact_state(x), **full.recover(x, r))
        v = vh[-1]
        vec = v[::2] - 1j * v[1::2]
        vec[0] = vec[0].real
        yield row, vec[:, None] * np.tile([1, 0, -1, 0], 2)


def approach(edge, even):
    """Use the real ±2 null direction to seed single and double symmetry breaking."""
    order, f = edge["H"], edge["Hz"]
    odd = np.roll(even, 1, axis=1) * (-1) ** np.arange(len(even))[:, None]
    side = 1 if f < F else -1
    for step in (0.04, 0.01):
        adj = FullRing(f + side * step, order)
        _, base, _ = alternating(adj, P, adj.free)
        for name, direction in (("even", even), ("both", even + odd)):
            seed = base + 0.30 * np.sqrt(step) * direction
            row, y = corrected(adj, P, name, seed)
            if y is None:
                raise ArithmeticError(f"lost split direction at {adj.frequency} Hz")
            yield dict(H=order, edge_Hz=f, Hz=adj.frequency, **row, **contact_state(y))


def switch(edge, even, f):
    """A larger predictor may land on another orbit. Verify the actual split pattern."""
    model = FullRing(f, edge["H"])
    _, base, _ = alternating(model, P, model.free)
    seed = base + 0.25 * np.sqrt(f - edge["Hz"]) * even
    row, x = corrected(model, P, "even", seed)
    if x is None:
        raise ArithmeticError("failed to switch from the lower transverse crossing")
    return dict(H=edge["H"], Hz=f, **row, **contact_state(x)), model, x


def blocks(G):
    return np.block([[G.real, G.imag], [-G.imag, G.real]])


def apply(A, v):
    return (A @ v.reshape(len(A), 16, -1)).reshape(v.shape)


class LocalBranch:
    """弧长接口 / Coordinate f is in Hz. G+Δf G' is exact in value and slope at Δf=0."""

    device = torch.device("cpu")
    timing_hook = None

    def __init__(self, full):
        dG, dg = derivative(full)
        self.A, self.g = blocks(full.G), pack(full.free)
        self.dA, self.dg = blocks(dG), pack(dg)
        self.size, self.f = len(self.g), full.frequency
        self.gap = Gap(tuple(range(8)), -P / KN, KN, integration="event")

    def scalar(self, x):
        return torch.as_tensor(x, dtype=torch.float64)

    def coefficients(self, q):
        return self.scalar(q).reshape(1, self.size)

    def forcing(self, f):
        return self.scalar(self.g + (float(f) - self.f) * self.dg)

    def projection(self, q):
        return prepare(self.gap, q.reshape(-1, 2, 8), 128)

    def equilibrium(self, q, f, jacobian, *, frequency=True):
        if not frequency:
            raise ValueError("the last column must be the frequency derivative")
        x = q[0].numpy()
        df = f.item() - self.f
        A = self.A + df * self.dA
        state = self.projection(x)
        r = state.force.ravel().copy()
        r[:8] -= P
        R = x + apply(A, r) - self.g - df * self.dg
        J = None
        if jacobian:
            j = np.eye(len(x)) + apply(A, state.jacobian[:, : len(x)])
            w = apply(self.dA, r) - self.dg
            J = self.scalar(np.column_stack((j, w))[None])
        return self.scalar(R[None]), J

    def equations(self, z, jacobian):
        return self.equilibrium(z[:, :-1], z[:, -1], jacobian)

    def advance(self, x, direction=-1):
        arc = ArcLengthSolver(self, 0.12, direction=direction, max_err=1e-11)
        q, f = self.coefficients(pack(x)), self.scalar(self.f)
        for _ in range(180):
            f, q = arc.solve_w_X(f, q)
            yield torch.cat((q, f.reshape(1, 1)), dim=1), arc.last_tangent


def graze(model, x):
    """擦边方程 / Add a stationary, zero-penetration constraint to R(X,f)=0."""
    minima = []
    for j in (0, 2):
        q = np.stack((x[:, j].real, -x[:, j].imag), axis=1)
        q[0, 0] += P / KN
        cuts = turning_phases(q)
        values = basis(cuts, len(x)) @ q.ravel()
        i = np.argmin(values)
        minima.append((values[i], cuts[i], j))
    _, theta, j = max(minima)
    z = np.r_[pack(x), model.frequency, theta]
    order = len(x) - 1
    for _ in range(10):
        branch = LocalBranch(model)
        R, J = branch.equations(branch.scalar(z[:-1][None]), True)
        C = np.zeros((3, len(z) - 2))
        for n in range(3):
            C[n, j::8] = basis(z[-1], len(x), order=n)
        gap, d1, d2 = C @ z[:-2]
        residual = np.r_[R[0].numpy(), gap + P / KN, d1]
        A = np.zeros((len(z), len(z)))
        A[:-2, :-1] = J[0].numpy()
        A[-2:, :-2] = C[:2]
        A[-2:, -1] = d1, d2
        if max(abs(residual)) < 1e-10:
            break
        z -= np.linalg.solve(A, residual)
        model = FullRing(z[-2], order)
    else:
        raise ArithmeticError("unresolved grazing point")
    singular = np.linalg.svd(A[:-2, :-2], compute_uv=False)[-1]
    if not (d2 > 1e-4 and singular > 1e-5):
        raise ArithmeticError("nonregular grazing")
    dx = np.linalg.solve(A[:-2, :-2], -A[:-2, -2])
    slope = C[0] @ dx
    y = unpack(z[:-2])
    r = unpack(branch.projection(z[:-2]).force.ravel())
    r[0] -= P
    # Verify the switch by new FE solutions, without differentiating through a double root.
    for df in (-0.002, 0.002):
        side = FullRing(model.frequency + df, order)
        _, q = corrected(side, P, "even", y + df * unpack(dx))
        if q is None or contact_state(q)["closed_joints"] != (2 if df * slope > 0 else 0):
            raise ArithmeticError("no change of contact regime across the grazing point")
    return dict(
        H=order,
        Hz=model.frequency,
        phase=z[-1],
        slope_um_Hz=slope,
        acceleration_um_rad2=d2,
        singular=singular,
        residual=max(abs(residual)),
        **differences(y),
        **model.recover(y, r),
    )


def fold(start, x, direction=-1):
    """Bracket the reversal and refresh the FE expansion until the fold is verified."""
    order = len(start.gains) - 1
    branch = LocalBranch(start)
    previous = None
    for z, t in branch.advance(x, direction):
        if previous is not None and direction * t[0, -1] < 0:
            z, t = refine_turn(branch.equations, previous, z, tol=1e-10)
            break
        previous = z
    else:
        raise ArithmeticError("no reversal bracket")
    for _ in range(5):
        f = z[0, -1].item()
        full = FullRing(f, order)
        branch = LocalBranch(full)
        residual, J = branch.equations(z, True)
        u, s, v = np.linalg.svd(J[0, :, :-1].numpy())
        if max(abs(residual[0].numpy())) < 1e-10 and s[-1] < 1e-9:
            break
        z, t = refine_turn(branch.equations, z - 0.07 * t, z + 0.07 * t, tol=1e-10)
    else:
        raise ArithmeticError("unresolved FE fold")

    q = z[0, :-1].numpy()
    state = branch.projection(q)
    d2 = state.directional(np.r_[v[-1], 0.0, 0.0])[:, : len(q)] @ v[-1]
    transverse = u[:, -1] @ J[0, :, -1].numpy()
    quadratic = u[:, -1] @ apply(branch.A, d2)
    if not (s[-2] > 1e-5 and abs(transverse) > 1e-6 and abs(quadratic) > 1e-6):
        raise ArithmeticError("degenerate fold")
    curvature = -quadratic / transverse
    reaction = unpack(state.force.ravel())
    reaction[0] -= P
    result = dict(
        H=order,
        Hz=f,
        singular=s[-1],
        second=s[-2],
        transverse=abs(transverse),
        quadratic=abs(quadratic),
        curvature=curvature,
        **differences(unpack(q)),
        **contact_state(unpack(q)),
        **full.recover(unpack(q), reaction),
    )
    # The local quadratic predicts two nearby states at the same frequency.
    df = np.copysign(0.02, curvature)
    adjacent = FullRing(f + df, order)
    step = np.sqrt(2 * df / curvature) * v[-1]
    sides = [corrected(adjacent, P, "even", unpack(q + sign * step)) for sign in (-1, 1)]
    if any(x is None for _, x in sides) or np.max(abs(sides[0][1] - sides[1][1])) < 0.01:
        raise ArithmeticError("lost distinct roots adjacent to the fold")
    return result, [dict(H=order, Hz=f + df, **row, **contact_state(x)) for row, x in sides]


def recover(start, x):
    """Use arc predictions to correct previously failed lower-frequency points."""
    previous = np.r_[pack(x), start.frequency]
    path = LocalBranch(start).advance(x)
    for target in (3123.5, 3123.3, 3123.15, 3123.0, 3122.5, 3121.5, 3120.0):
        for z, _ in path:
            current = z[0].numpy()
            if current[-1] <= target:
                break
            previous = current
        else:
            raise ArithmeticError("missed the target frequency")
        weight = (target - current[-1]) / (previous[-1] - current[-1])
        seed = unpack((current + weight * (previous - current))[:-1])
        full = FullRing(target, 7)
        check, x = corrected(full, P, "both", seed)
        if x is None:
            raise ArithmeticError("lost the split pattern")
        yield dict(Hz=target, H=7, correction_um=np.max(abs(x - seed)), **check), x
        previous = current

    full = FullRing(target, 31)
    for h in (15, 31):
        seed = np.pad(x, ((0, h + 1 - len(x)), (0, 0)))
        check, x = corrected(full, P, "both", seed)
        if x is None:
            raise ArithmeticError("lost the higher-order split solution")
        yield dict(Hz=target, H=h, correction_um=np.max(abs(x - seed)), **check), x


def contrast(full, x):
    """基频差振幅 / Implicit slope of |X₁₀ − X₁₂| along a regular branch."""
    model = LocalBranch(full)
    z = model.scalar(np.r_[pack(x), full.frequency][None])
    R, J = model.equations(z, True)
    J = J[0].numpy()
    y = x[1, 0] - x[1, 2]
    singular = np.linalg.svd(J[:, :-1], compute_uv=False)[-1]
    if max(abs(R[0].numpy())) > 1e-8 or abs(y) < 1e-8 or singular < 1e-5:
        raise ArithmeticError("contrast requires a regular split solution")
    dx = unpack(np.linalg.solve(J[:, :-1], -J[:, -1]))
    dy = dx[1, 0] - dx[1, 2]
    slope = (y.conjugate() * dy).real / abs(y)
    return dict(contrast_um=abs(y), slope_um_Hz=slope, singular=singular)


def peak(seed, order):
    """Rebuild the FE receptance at every trial. Check both sides of the stationary point."""
    guess = np.pad(seed, ((0, order + 1 - len(seed)), (0, 0)))
    rows = {}

    def evaluate(f):
        if f not in rows:
            full = FullRing(f, order)
            x, r = balance(full.G, full.free, P, guess)
            diff = differences(x)
            if min(diff.values()) < 1e-6:
                raise ArithmeticError("lost double split during peak search")
            rows[f] = dict(
                H=order, Hz=f, **contrast(full, x), **contact_state(x), **diff, **full.recover(x, r)
            )
        return rows[f]["slope_um_Hz"]

    f = brentq(evaluate, 3123.3, 3123.4, xtol=1e-9)
    if not (evaluate(f - 0.01) > 0 > evaluate(f + 0.01)):
        raise ArithmeticError("no maximum bracket")
    left, center, right = (rows[t] for t in (f - 0.01, f, f + 0.01))
    if abs(center["slope_um_Hz"]) > 1e-7 or center["contrast_um"] <= max(
        left["contrast_um"], right["contrast_um"]
    ):
        raise ArithmeticError("unresolved contrast maximum")
    return [left, center, right]


def resonances(start, x):
    """Trace the two ends independently, including the third root between the folds."""
    order = len(x) - 1
    left, pair = fold(start, x)
    low, high = frequency_edges(order)
    edges = [low[0], high[0]]
    nearby = [*approach(*low), *approach(*high)]
    first, initial, seed = switch(*low, 3120)
    lower = [first, switch(*low, 3125)[0]]
    row, model, q = switch(*low, left["Hz"] + 0.02)
    if min(abs(row["even_um"] - s["even_um"]) for s in pair) < 0.01:
        raise ArithmeticError("third orbit merged with a fold neighbor")
    right, adjacent = fold(model, q, 1)
    grazing = [graze(initial, seed), graze(model, q)]
    if not (left["curvature"] > 0 > right["curvature"] and left["Hz"] < right["Hz"]):
        raise ArithmeticError("inconsistent fold orientations")
    print(order, left["Hz"], right["Hz"], flush=True)
    return dict(
        fold=[left, right],
        sides=[row, *pair, *adjacent],
        frequency=edges,
        nearby=nearby,
        lower=[*lower, row],
        grazing=grazing,
    )


def figure(fold, sides, frequency, nearby, lower, grazing, arc, peaks):
    from scipy.interpolate import CubicHermiteSpline

    from papers.output import plot, save

    fig, ((recovery, roots), (branch, crest)) = plot(2, 2)

    def points(ax, data, marker, label):
        ax.plot(
            [r["Hz"] for r in data],
            [r["even_um"] for r in data],
            marker,
            label=label,
            markersize=3.5 if marker == "o" else 6,
        )

    points(recovery, [r for r in arc if r["H"] == 7], "o-", "Both split")
    points(recovery, [r for r in lower if r["H"] == 7], "s", "Even split")
    points(recovery, grazing[:2], "x", "Grazing")
    recovery.set(
        title="H7 / Recovered low-frequency solutions",
        xlabel="Frequency (Hz)",
        ylabel="Max |x₀ − x₂| (µm)",
    )
    recovery.legend()
    points(roots, fold[-2:], "D", "Simple fold")
    points(roots, grazing[-1:], "x", "Grazing")
    for count in (0, 2):
        sample = [r for r in sides[-5:] if r["closed_joints"] == count]
        points(roots, sample, "o", f"{count} always closed")
    roots.set(
        title="H31 / Single split near two folds",
        xlabel="Frequency (Hz)",
        ylabel="Max |x₀ − x₂| (µm)",
    )
    roots.legend()
    roots.axvline(sides[-5]["Hz"], ls=":", color="0.65", zorder=0)
    for row, off in zip(sorted(sides[-5:-2], key=lambda r: r["even_um"]), (0, -8, 6)):
        roots.annotate(
            f"{row['even_um']:.4f}",
            (row["Hz"], row["even_um"]),
            xytext=(9, off),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    roots.ticklabel_format(useOffset=False)
    for edge in frequency[-2:]:
        for pattern in ("even", "both"):
            data = [r for r in nearby if r["edge_Hz"] == edge["Hz"] and r["status"] == pattern]
            branch.plot(
                [0] + [abs(r["Hz"] - edge["Hz"]) for r in data[::-1]],
                [0] + [r["even_um"] ** 2 for r in data[::-1]],
                "o-",
                label=f"{edge['Hz']:.2f} Hz / {pattern}",
            )
    branch.set(
        title="H31 / Approach to the alternating state",
        xlabel="Inward frequency offset (Hz)",
        ylabel="Squared difference (µm²)",
    )
    branch.legend()
    for start in range(0, len(peaks), 3):
        trio = peaks[start : start + 3]
        x = [1e3 * (r["Hz"] - 3123.346) for r in trio]
        y = [1e3 * (r["contrast_um"] - 6.661) for r in trio]
        guide = CubicHermiteSpline(x, y, [r["slope_um_Hz"] for r in trio])
        grid = np.linspace(x[0], x[-1])
        (line,) = crest.plot(grid, guide(grid), label=f"H{int(trio[1]['H'])}")
        crest.plot(x, y, "o", color=line.get_color())
    crest.set(
        title="Both split / First harmonic contrast",
        xlabel="Frequency offset from 3123.346 Hz (mHz)",
        ylabel="Contrast above 6.661 µm (nm)",
    )
    crest.legend(loc="lower center", ncol=3)
    save(PAPER, "full_symmetry_arcs", fig)


def main():
    from papers.output import table

    ring, targets, _ = study(normal_modes(8))
    states = {name: project(ring, *targets[name], 7, P) for name in ("even", "both")}
    for f in range(F, 3129, -5):
        full = FullRing(f, 7)
        for name, x in list(states.items()):
            states[name], _ = balance(full.G, full.free, P, x)

    tables = {}
    x = states["even"]
    for order in (7, 15, 31):
        start = full if order == 7 else FullRing(3130, order)
        if order > 7:
            seed = np.pad(x, ((0, order + 1 - len(x)), (0, 0)))
            x, _ = balance(start.G, start.free, P, seed)
        for name, rows in resonances(start, x).items():
            tables.setdefault(name, []).extend(rows)
            table(PAPER, "full_symmetry_" + name, tables[name])

    start = FullRing(3125, 7)
    x, _ = balance(start.G, start.free, P, states["both"])
    arc, peaks = [], []
    for row, x in recover(start, x):
        arc.append(row)
        if row["Hz"] == 3123.3:
            for h in (7, 15, 31):
                peaks.extend(peak(x, h))
                print(h, "peak", peaks[-2]["Hz"], flush=True)
                table(PAPER, "full_symmetry_peaks", peaks)
    table(PAPER, "full_symmetry_arc", arc)
    figure(**tables, arc=arc, peaks=peaks)


if __name__ == "__main__":
    main()
