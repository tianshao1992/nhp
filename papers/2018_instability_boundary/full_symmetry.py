"""八接头 HBM / Exact sector receptances on the original H8 mesh.

Solve eight independent normal displacement histories. A reduced orbit
supplies only the initial guess. Test a specific transverse Hill subspace,
without inferring all Floquet multipliers from the absence of a real root.
"""

from math import pi, tau

import numpy as np
from scipy.optimize import brentq

from nhp import HBConfig
from nhp.forces import Gap
from nhp.forces.analytic.gap import prepare
from nhp.harmonic import solve_receptance
from nhp.local import SolverError
from papers.disk import ALPHA, BETA, factor, modes

from .bloch import KN, PAPER, Pair, normal_modes
from .symmetry import SplitOrbit, study

# d_j = Σ_k E_jk D_k. Use all eight orders even for symmetric initial states.
E = np.fft.fft(np.eye(8), axis=0)
F, P = 3140, 0.16


def columns(sector, frequency, h, exponent=0.0):
    """Nodal response to a normal force and to the prescribed EO4 load pattern."""
    w = tau * frequency * (h - 1j * exponent)
    with factor(sector.dynamic(w)) as solve:
        return solve(sector.ports[1:].conj().T.astype(complex, copy=False))


def physical(gains, drive):
    """Convert order-dependent compliances into an eight-joint receptance."""
    G = (E * gains[:, None, :]) @ E.conj().T / 8
    if np.max(abs(G[0].imag)) > 1e-10:
        raise ArithmeticError("unexpected complex static response")
    G[0] = G[0].real
    free = np.zeros_like(gains, dtype=complex)
    free[1] = drive * E[:, 4]
    return G, free


def balance(G, free, p, initial):
    """Move −p to the mean load, solve using the nhp event-projected Gap, undo the shift."""
    nh, n = initial.shape
    g = free[:nh].copy()
    g[0] += G[0] @ np.full(n, p)
    law = Gap(tuple(range(n)), -p / KN, KN, integration="event")
    cfg = HBConfig(nh - 1, max(128, 4 * nh), "analytic")
    x, r = solve_receptance(G[:nh], g, law, cfg, initial=initial, reuse_state=True)
    r[0] -= p
    return x, r


class FullRing:
    """Exact frequency-by-frequency FE solves. No eigenvectors or static offset enter G."""

    def __init__(self, frequency, order):
        if not 0 < frequency < np.inf or order < 1:
            raise ValueError("positive drive frequency and harmonic order required")
        self.frequency = frequency
        self.sectors = [modes(k) for k in range(8)]
        self.fields = []
        self.gains = np.empty((order + 1, 8), complex)
        for k, sector in enumerate(self.sectors):
            fields = np.array([columns(sector, frequency, h) for h in range(order + 1)])
            self.fields.append(fields)
            self.gains[:, k] = fields[:, :, 0] @ sector.ports[1]
        drive = self.sectors[4].ports[1] @ self.fields[4][1, :, 1]
        self.G, self.free = physical(1e6 * self.gains, 1e6 * drive)

    def reduced(self, families, corrected):
        """Comparison only. Static corrections are applied to both port and drive."""
        gains = np.empty_like(self.gains)
        h = tau * self.frequency * np.arange(len(gains))[:, None]
        for k in range(8):
            a = families[min(k, 8 - k)]
            z = a.lam - h**2 + 1j * h * (ALPHA + BETA * a.lam)
            gains[:, k] = (a.jump**2 / z).sum(axis=1)
            if k == 4:
                transfer = (a.jump * a.force / z).sum(axis=1)
                drive = transfer[1]
                if corrected:
                    drive += self.sectors[k].ports[1] @ self.fields[k][0, :, 1] - transfer[0]
        if corrected:
            gains += self.gains[0] - gains[0]
        return physical(1e6 * gains, 1e6 * drive)

    def defect(self, x, r):
        """Residual of the full interface equation, even when x came from a reduced model."""
        y = self.free[: len(x)] - np.einsum("hij,hj->hi", self.G[: len(x)], r)
        return np.max(abs(x - y))

    def recover(self, x, r):
        """各波数逐节点回代 / Verify equilibrium, jumps and mean per-sector cycle work."""
        field = jump = damping = work = 0.0
        Y, N = np.fft.ifft(x, axis=1), np.fft.ifft(r, axis=1)
        for k, s in enumerate(self.sectors):
            for h in range(len(x)):
                load = np.array([-N[h, k], float(k == 4 and h == 1)])
                u = self.fields[k][h] @ load
                w = tau * self.frequency * h
                ku, mu = s.stiffness @ u, s.mass @ u
                cu = ALPHA * mu + BETA * ku
                residual = ku + 1j * w * cu - w * w * mu - s.ports[1:].conj().T @ load
                field = max(field, np.linalg.norm(residual))
                jump = max(jump, abs(1e6 * (s.ports[1] @ u) - Y[h, k]))
                if k == 4 and h == 1:
                    work = -1e6 * pi * (s.ports[2] @ u).imag
                damping += 1e6 * pi * h * w * np.vdot(u, cu).real
        contact = -pi * np.sum(np.arange(len(x))[:, None] * (N.conj() * Y).imag)
        power = abs(work - damping - contact)
        if not (field < 1e-7 and jump < 1e-8 and abs(contact) < 1e-8 and power < 1e-7):
            raise ArithmeticError(f"FE balance failed: {field=} {jump=} {contact=} {power=}")
        return dict(
            field_N=field,
            jump_um=jump,
            input_uJ=work,
            damping_uJ=damping,
            contact_uJ=contact,
            defect_uJ=power,
        )


def project(ring, state, phase, order, p):
    """Rotate a modal time-domain orbit to a common cosine excitation."""
    t = tau * np.arange(4096) / 4096
    y = ring.B @ ring.direct(state, p, phase, samples=t)[: ring.n]
    x = np.fft.rfft(y, axis=1).T[: order + 1] * 2 / len(t)
    x[0] *= 0.5
    return x * np.exp(-1j * phase * np.arange(order + 1)[:, None])


def differences(x):
    """Maximal two-sector differences on an 8192-point diagnostic grid."""
    # The real Fourier convention doubles the AC phasors only.
    values = np.fft.irfft(x, axis=0, n=8192) * 4096 + x[0].real / 2
    even = max(abs(values[:, 0] - values[:, 2]))
    odd = max(abs(values[:, 1] - values[:, 3]))
    return dict(even_um=even, odd_um=odd)


def tangent(x, p):
    """Exact Fourier tangent for a single unilateral contact."""
    pairs = np.stack((x.real, -x.imag), axis=1)[:, :, None]
    gap = Gap((0,), -p / KN, KN, integration="event")
    return prepare(gap, pairs, 128).jacobian[:, : pairs.size]


def hill(g, jacobian):
    """Real matrix I+G(σ)J in cosine-sine pairs, including the dummy sine at DC."""
    B = np.array([[g.real, g.imag], [-g.imag, g.real]]).transpose(2, 0, 1)
    return np.eye(len(jacobian)) + (B @ jacobian.reshape(len(g), 2, -1)).reshape(jacobian.shape)


def growth(full, x, p, channel):
    """Search a *real* growing perturbation supported on even or odd joints.

    This invariant subspace exists only when the four selected histories coincide.
    Signed order ±2 has equal receptance by transpose reciprocity.
    """
    if channel not in (0, 1) or np.max(abs(x[:, channel::2] - x[:, channel, None])) > 1e-8:
        raise ValueError("expected four synchronized joints on the selected sublattice")
    nh = len(x)
    sector = full.sectors[2]
    J = tangent(x[:, channel], p)

    def shifted(s):
        cols = np.array([columns(sector, full.frequency, h, s)[:, 0] for h in range(nh)])
        return cols, hill(1e6 * (cols @ sector.ports[1]), J)

    def objective(s):
        return np.linalg.det(shifted(s)[1])

    det0 = np.linalg.det(hill(1e6 * full.gains[:nh, 2], J))
    if det0 * objective(0.025) >= 0:
        raise ArithmeticError("no bracket for a positive real Floquet exponent")
    s = brentq(objective, 0, 0.025, xtol=1e-12)
    cols, A = shifted(s)
    _, values, vh = np.linalg.svd(A)
    v = vh[-1]
    v /= np.linalg.norm(v)
    y = v[::2] - 1j * v[1::2]
    r = J @ v
    traction = r[::2] - 1j * r[1::2]
    field = jump = 0.0
    for h, u in enumerate(-cols * traction[:, None]):
        w = tau * full.frequency * (h - 1j * s)
        residual = sector.dynamic(w) @ u + sector.ports[1].conj() * traction[h]
        field = max(field, np.linalg.norm(residual))
        jump = max(jump, abs(1e6 * (sector.ports[1] @ u) - y[h]))
    if not (s > 0 and field < 1e-7 and jump < 1e-8 and values[-1] < 1e-9 and values[-2] > 1e-6):
        raise ArithmeticError("failed transverse FE mode check")
    return dict(
        channel=channel,
        exponent=s,
        multiplier=np.exp(tau * s),
        singular=values[-1],
        next_singular=values[-2],
        mode_residual_N=field,
        mode_jump_um=jump,
    )


def alternating(full, p, seed):
    """The alternating orbit has k=0 for even harmonics and k=4 for odd ones."""
    n = len(seed)
    h = np.arange(n)
    G = 1e6 * full.gains[h, 4 * (h % 2), None, None]
    G[0] = G[0].real
    x, r = balance(G, full.free[:n, :1], p, seed[:, :1])
    det = np.linalg.det(hill(1e6 * full.gains[:n, 2], tangent(x[:, 0], p)))
    return det, x * E[:, 4 * (h % 2)].T, r * E[:, 4 * (h % 2)].T


def pressure_edges(full, seed):
    """Track the two sampled transverse +1 boundaries with no modal truncation."""
    h = len(seed) - 1
    for a, b in ((0.10, 0.14), (0.18, 0.20)):
        p = brentq(lambda pressure: alternating(full, pressure, seed)[0], a, b)
        det, x, r = alternating(full, p, seed)
        yield dict(H=h, p_N=p, det=det, **full.recover(x, r))


def narrow_seeds(families, ring, order):
    """Three independent time-domain seeds near the upper transverse crossing."""
    pair = Pair(families, F, 2)
    d = brentq(lambda t: pair.rho(t) - 1, 0.5, 1.5)
    p = Pair(families, F, 0).orbit(d).p + 1e-5
    model = SplitOrbit(families, F, True)
    seeds = {}
    for long in (False, True):
        branch = model.trace(long=long)
        for (_, x), (_, y) in zip(branch, branch[1:]):
            a, b = x[model.size - 1], y[model.size - 1]
            if (p - a) * (p - b) < 0:
                state = model.correct(x + (y - x) * ((p - a) / (b - a)), preload=p)
                seeds[("small", "middle", "large")[len(seeds)]] = project(
                    ring, *model.state(state), order, p
                )
    if len(seeds) != 3:
        raise ArithmeticError("missing reduced branch")
    return seeds


def corrected(full, p, expected, seed):
    """Classify a failed or merged correction separately from a new branch."""
    row = dict(status="unresolved", even_um=None, odd_um=None, field_N=None, jump_um=None)
    try:
        x, r = balance(full.G, full.free, p, seed)
    except SolverError as exc:
        row["status"] = str(exc)
        return row, None
    diff = differences(x)
    pattern = int(diff["even_um"] > 1e-6) + 2 * int(diff["odd_um"] > 1e-6)
    status = ("alternating", "even", "odd", "both")[pattern]
    if np.max(abs(x[:, :4] - x[:, 4:])) > 1e-7:
        status = "other"
    check = full.recover(x, r)
    row.update(status=status, **diff, field_N=check["field_N"], jump_um=check["jump_um"])
    return row, x if status == expected else None


def sweep(center, seeds):
    """Short frequency sweep in both directions, preserving rejected trials."""
    for sign in (-1, 1):
        states = {name: x[:8] for name, x in seeds.items()}
        for f in range(F, F + 21 * sign, 5 * sign):
            full = center if f == F else FullRing(f, 7)
            for name, seed in list(states.items()):
                check, x = corrected(full, P, name, seed)
                determinant = None
                if x is not None:
                    states[name] = x
                    if name == "alternating":
                        determinant = np.linalg.det(
                            hill(1e6 * full.gains[: len(x), 2], tangent(x[:, 0], P))
                        )
                else:
                    del states[name]
                if f != F or sign == -1:
                    yield dict(Hz=f, seed=name, **check, alternating_det=determinant)


def main():
    from papers.output import plot, save, table

    families = normal_modes(8)
    ring, targets, _ = study(families)
    seeds = {name: project(ring, *target, 31, P) for name, target in targets.items()}
    near = narrow_seeds(families, ring, 31)
    full = FullRing(F, 31)
    rows, edges, roots, window = [], [], [], []
    for h in (3, 7, 15, 31):
        n = h + 1
        base = seeds["alternating"][:n]
        edges.extend(pressure_edges(full, base))
        for name, seed in seeds.items():
            x, r = balance(full.G, full.free, P, seed[:n])
            row = dict(H=h, pattern=name, **differences(x), **full.recover(x, r))
            for key, static in (("modal", False), ("static", True)):
                y, q = balance(*full.reduced(families, static), P, seed[:n])
                row[key + "_defect_um"] = full.defect(y, q)
                row[key + "_error_um"] = np.max(abs(x - y))
            rows.append(row)
            if name != "both":
                roots.append(
                    dict(H=h, p_N=P, pattern=name, **growth(full, x, P, int(name == "even")))
                )
        # Same absolute preload as the 22-mode study, then +10 μN from the current edge.
        for p in (0.1921156914999027, edges[-1]["p_N"] + 1e-5):
            det, x, r = alternating(full, p, base)
            full.recover(x, r)
            if det < 0 and h == 31:
                roots.append(dict(H=h, p_N=p, pattern="alternating", **growth(full, x, p, 0)))
            for label, seed in near.items():
                check, _ = corrected(full, p, "both", seed[:n])
                window.append(dict(H=h, p_N=p, det=det, seed=label, **check))
        print(h, "transverse edges", [row["p_N"] for row in edges[-2:]], flush=True)
        for name, data in (
            ("balance", rows),
            ("edges", edges),
            ("growth", roots),
            ("window", window),
        ):
            table(PAPER, "full_symmetry_" + name, data)
    scan = list(sweep(full, seeds))
    table(PAPER, "full_symmetry_scan", scan)
    fig, (path, convergence) = plot()
    for name in ("even", "both"):
        data = sorted((r for r in scan if r["seed"] == r["status"] == name), key=lambda r: r["Hz"])
        path.plot([r["Hz"] for r in data], [r["even_um"] for r in data], "o-", label=name)
    path.set(
        title="H7 / corrected branches only", xlabel="Frequency (Hz)", ylabel="Max |x₀ − x₂| (µm)"
    )
    path.legend()
    data = [r for r in rows if r["pattern"] == "both"]
    for key in ("modal", "static"):
        convergence.semilogy(
            [r["H"] for r in data], [r[key + "_defect_um"] for r in data], "o-", label=key
        )
    convergence.set(
        title="Both groups split / 3140 Hz",
        xlabel="Harmonic order",
        ylabel="Full interface residual (µm)",
    )
    convergence.legend()
    save(PAPER, "full_symmetry", fig)


if __name__ == "__main__":
    main()
