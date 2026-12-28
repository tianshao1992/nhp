"""双切向叶冠扰动 / All spatial orders about a positive-pressure EO4 stick/slip orbit."""

import argparse
from dataclasses import dataclass
from math import sqrt, tau

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import cholesky, expm, solve_triangular, svd, svdvals
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import eigsh

from nhp.analysis.jenkins_cycle import Cycle, SwitchError, Variation
from nhp.models.ndcsi4 import PITCH, shroud_map
from papers.disk import ALPHA, BETA, geometry
from papers.shroud import surface

from . import jenkins_modes as base


@dataclass(frozen=True)
class Ring:
    nominal: base.Modes
    values: np.ndarray
    ports: np.ndarray

    def truncate(self, count):
        return Ring(self.nominal.truncate(count), self.values[:, :count], self.ports[..., :count])

    def block(self, r, hz, law):
        """δq_j = exp(−ir j θ) [B_r, (−1)^j B_(r+4)] δx."""
        if type(r) is not int or r not in range(4):
            raise ValueError("Expected order 0 through 3")
        w = tau * hz
        lam = self.values[[r, r + 4]].ravel()
        b, g = self.ports[[r, r + 4]]
        ports = np.vstack([np.concatenate([b, g], axis=2), np.concatenate([b, -g], axis=2)])
        if r == 0:
            ports = ports.real
        return Variation(
            lam / w**2,
            (ALPHA + BETA * lam) / w,
            ports,
            self.weights(hz, 2),
            law,
        )

    def physical(self, hz, law, phase=0.0):
        """Independent real ring coordinates (0,4,1c,1s,2c,2s,3c,3s)."""
        real = []
        for j in range(8):
            rows = [self.ports[0].real, (-1) ** j * self.ports[4].real]
            for r in (1, 2, 3):
                x = sqrt(2) * np.exp(-1j * j * PITCH * r) * self.ports[r]
                rows.extend([x.real, -x.imag])
            real.append(np.concatenate(rows, axis=2))
        w = tau * hz
        lam = self.values[[0, 4, 1, 1, 2, 2, 3, 3]].ravel()
        f = np.zeros_like(lam)
        n = self.values.shape[1]
        f[n : 2 * n] = self.nominal.load[1]
        scale = 1e6 / w**2
        return Cycle(
            lam / w**2,
            (ALPHA + BETA * lam) / w,
            np.vstack(real),
            scale * f,
            self.weights(hz, 8),
            law,
            phase=phase,
        )

    def weights(self, hz, classes):
        if not 0 < hz < np.inf or classes not in (2, 8):
            raise ValueError("Require positive frequency and two or eight contact classes")
        return 1e6 / (tau * hz) ** 2 * np.tile(self.nominal.area, classes) / classes


def modes(count, divisions=0):
    """Re-use orders 0 and 4. The real mesh gives B_(8−k) = conj(B_k)."""
    nominal = base.basis(count, divisions)
    x, _, _, fe, t0, t1, crown, area = geometry(backend="skfem", device=None, split=1)
    surf = surface(x[crown[1]], area, divisions)
    values = np.empty((8, count))
    ports = np.empty((8, len(surf.area), 3, count), complex)
    values[[0, 4]] = nominal.values
    ports[[0, 4]] = nominal.ports
    for r in (1, 2, 3):
        phase = r * PITCH
        t = t0 + np.exp(-1j * phase) * t1
        m, k = [t.conj().T @ a @ t for a in [fe.M, fe.K]]
        lam, v = eigsh(
            k, M=m, k=count, sigma=0, v0=np.random.default_rng(10).normal(size=k.shape[0])
        )
        order = np.argsort(lam)
        lam, v = lam[order], v[:, order]
        ku = k @ v
        defect = np.linalg.norm(ku - (m @ v) * lam, axis=0) / np.linalg.norm(ku, axis=0)
        if (
            min(lam) <= 0
            or max(defect) > 1e-7
            or np.max(abs(v.conj().T @ (m @ v) - np.eye(count))) > 1e-8
        ):
            raise ArithmeticError("Unreliable mode projection")
        b = surf.lift.T @ shroud_map(len(x), crown, phase) @ t @ v
        values[r] = values[8 - r] = lam
        ports[r] = b.reshape(-1, 3, count)
        ports[8 - r] = ports[r].conj()
    return Ring(nominal, values, ports)


@dataclass(frozen=True)
class Arc:
    start: float
    stop: float
    active: np.ndarray
    state: object
    entry: tuple | None


def arcs(system, shot):
    """Reconstruct the nominal motion, checking every known switching surface."""
    s = system
    if shot.error > 1e-8:
        raise SwitchError("A closed orbit is required")
    x = shot.initial.copy()
    start = 0.0
    mask = np.zeros(s.m, bool)
    result = []
    for end, j, enter in (*shot.events, (tau, None, False)):
        if not start < end <= tau or (j is not None and not 0 <= j < s.m):
            raise SwitchError("Invalid switch schedule")
        active = np.flatnonzero(mask)
        ivp = solve_ivp(
            s._rhs(active, False),
            (start, end),
            x,
            method="DOP853",
            rtol=1e-12,
            atol=2e-14,
            max_step=tau / 128,
            dense_output=True,
        )
        if not ivp.success:
            raise SwitchError(ivp.message)
        s._monitor(ivp.y, mask, 1e-11)
        x = ivp.y[:, -1].copy()
        incoming = None
        if j is not None:
            if mask[j] == enter or abs(s._guard(j, mask[j])(end, x)) > 1e-8:
                raise SwitchError("Inconsistent event sequence")
            if enter:
                traction = s.trial(x)[1][j]
                incoming = j, traction / np.linalg.norm(traction)
            s._switch(end, x, j, mask[j], False)
            mask[j] = enter
        result.append(Arc(start, end, active, ivp.sol, incoming))
        start = end
    if mask.any() or np.max(abs(shot.initial - x)) > 1e-8:
        raise SwitchError("Base replay did not close")
    return result


def transport(system, paths, variation, *, rtol=1e-10, steps=64):
    """One complex pair or a real ring, sharing nominal directions and switching phases."""
    s = system
    count = variation.m // s.m
    if count not in (1, 4) or count * s.m != variation.m or variation.law != s.law:
        raise ValueError("Expected a wave pair or a real ring")
    if not 1e-13 <= rtol <= 1e-5 or type(steps) is not int or steps < 8:
        raise ValueError("Invalid integration controls")
    n = variation.size
    flow = np.eye(n, dtype=variation.linear.dtype)
    offset = np.arange(count) * s.m
    for arc in paths:
        if len(arc.active) == 0:
            flow = expm(variation.linear * (arc.stop - arc.start)) @ flow
        else:
            ix = arc.active
            total = (offset[:, None] + ix).ravel()
            elastic = s.elastic[ix]
            slope = s.limit[ix]
            cols = s._rows(ix)

            def rhs(t, y):
                z = arc.state(t)
                x, v = z[: s.n], z[s.n : 2 * s.n]
                trial = elastic @ x + z[cols].reshape(-1, 2)
                length = np.linalg.norm(trial, axis=1)
                u = trial / length[:, None]
                speed = elastic @ v
                lam = (u * speed).sum(axis=1) - slope @ v
                matrix = y.reshape(n, n)
                change = variation.linear @ matrix
                if count == 1:
                    variation.slide(change, matrix, ix, length, u, speed, lam)
                else:
                    variation.slide(
                        change,
                        matrix,
                        total,
                        np.tile(length, count),
                        np.tile(u, (count, 1)),
                        np.tile(speed, (count, 1)),
                        np.tile(lam, count),
                    )
                return change.ravel()

            ivp = solve_ivp(
                rhs,
                (arc.start, arc.stop),
                flow.ravel(),
                method="DOP853",
                rtol=rtol,
                atol=0.02 * rtol,
                max_step=tau / steps,
                t_eval=[arc.stop],
            )
            if not ivp.success:
                raise SwitchError(ivp.message)
            flow = ivp.y[:, -1].reshape(n, n)
        if arc.entry:
            # Four physical contacts enter together. Each correction touches only its own c.
            j, u = arc.entry
            for idx in offset + j:
                variation.entry(flow, idx, u)
    return flow


def split(count, points):
    """Map a real ring state to four Bloch pairs, each with two contact classes."""
    n = 8 * count
    size = 2 * n + 16 * points
    ident = np.eye(size)

    def modal(idx):
        real = ident[idx : idx + n].reshape(8, count, -1)
        out = np.empty_like(real, dtype=complex)
        out[[0, 4]] = real[:2]
        for r in (1, 2, 3):
            out[r] = (real[2 * r] + 1j * real[2 * r + 1]) / sqrt(2)
            out[8 - r] = out[r].conj()
        return out

    x, v = modal(0), modal(n)
    c = ident[2 * n :].reshape(8, 2 * points, size)
    transform = []
    for r in range(4):
        phase = np.exp(1j * r * PITCH * np.arange(8))
        z = np.vstack([phase[p::2] @ c[p::2].reshape(4, -1) for p in (0, 1)]).reshape(-1, size) / 4
        transform.append(np.vstack([x[r], x[r + 4], v[r], v[r + 4], z]))
    return np.array(transform)


def initial(system, x):
    a, b, c = np.split(x, [system.n, 2 * system.n])
    return np.r_[a, np.zeros(3 * len(a)), b, np.zeros(3 * len(b)), np.tile(c, 4)]


def metric(variation, weights):
    """Twice the incremental kinetic plus elastic energy at a strictly stuck cut."""
    v = variation
    n = v.n
    w = np.eye(v.size, dtype=v.linear.dtype)
    w[:n, :n] = -v.linear[n : 2 * n, :n]
    w[:n, 2 * n :] = -v.linear[n : 2 * n, 2 * n :]
    w[2 * n :, :n] = w[:n, 2 * n :].conj().T
    w[2 * n :, 2 * n :] = np.diag(np.repeat(weights / v.law.kt, 2))
    return w


@dataclass(frozen=True)
class Gain:
    rho: float
    one: float
    two: float
    fixed: float
    impulse: float
    vector: np.ndarray


def gain(flow, energy, n):
    """Induced norms over one and two periods in the initial sticking section."""
    upper = cholesky(energy)
    normal = solve_triangular(upper.T, (upper @ flow).T, lower=True).T
    _, singular, vt = svd(normal)
    vector = solve_triangular(upper, vt[0].conj())
    # U is upper triangular in (x,v,c); velocity is orthogonal to both x and c.
    fixed = svdvals(normal[:, : 2 * n])[0]
    impulse = svdvals(normal[:, n : 2 * n])[0]
    return Gain(
        max(abs(np.linalg.eigvals(flow))),
        singular[0],
        svdvals(normal @ normal)[0],
        fixed,
        impulse,
        vector,
    )


def blocks(ring, system, shot, paths, hz, *, rtol=1e-10, steps=64):
    """Compute the four physical pairs. Freeze only δR in a second, diagnostic solve."""
    matrices = []
    gains = []
    frozen = []
    for r in range(4):
        v = ring.block(r, hz, system.law)
        w = metric(v, ring.weights(hz, 2))
        flow = transport(system, paths, v, rtol=rtol, steps=steps)
        matrices.append(flow)
        gains.append(gain(flow, w, v.n))
        v.limit.fill(0.0)
        frozen.append(gain(transport(system, paths, v, rtol=rtol, steps=steps), w, v.n))
    if max(g.one for g in frozen) > 1 + 1e-8:
        raise SwitchError("Frozen-pressure incremental energy grew")
    if np.max(abs(matrices[0] - shot.period)) > 1e-6:
        raise SwitchError("ND0/4 block differs from the coupled shooting tangent")
    return np.array(matrices), gains, frozen


def real_direction(system, T, vector):
    """Embed the leading ND1/5 vector and its conjugate in the physical ring."""
    # Rows of T are orthogonal with norm one for mechanics and one half for histories.
    u = vector.copy()
    u[2 * system.n :] *= 4
    z = T[1].conj().T @ u
    d = z.real if np.linalg.norm(z.real) >= np.linalg.norm(z.imag) else z.imag
    return d / np.linalg.norm(d)


def audit(ring, system, shot, paths, hz, matrices, gains, *, step=1e-5, newmark_steps=()):
    """Verify the entire ring operator, then perturb the nonlinear equations without a schedule."""
    if not 0 < step < np.inf:
        raise ValueError("Require a positive perturbation step")
    real = ring.physical(hz, system.law, system.phase)
    w = metric(real, ring.weights(hz, 8))
    flow = transport(system, paths, real)
    T = split(ring.values.shape[1], len(ring.nominal.area))
    mismatch = np.max(abs(T @ flow - matrices @ T))
    spectrum = np.linalg.eigvals(matrices).ravel()
    distance = abs(spectrum[:, None] - np.linalg.eigvals(flow))
    spectral = np.max(distance[linear_sum_assignment(distance)])
    direction = real_direction(system, T, gains[1].vector)
    start = initial(system, shot.initial)
    action = flow @ direction

    def check(run):
        plus = run(start + step * direction)
        minus = run(start - step * direction)
        diff = (plus - minus) / (2 * step)
        ratio = np.sqrt((diff @ w @ diff) / (direction @ w @ direction))
        return ratio, np.max(abs(diff - action))

    def nonlinear(x):
        result = real.run(x, tangent=False, rtol=1e-12, steps=128)
        if len(result.events) != 4 * len(shot.events):
            raise SwitchError("Changed number of slip events")
        return result.end

    measured, difference = check(nonlinear)
    if max(mismatch, spectral, difference, abs(measured - gains[1].one)) > 1e-6:
        raise SwitchError("Unresolved independent ring check")
    report = dict(
        states=real.size,
        events=4 * len(shot.events),
        operator=mismatch,
        spectrum=spectral,
        measured=measured,
        difference=difference,
    )
    for steps in newmark_steps:
        ratio, error = check(lambda x: base.newmark(real, x, steps))
        report[f"newmark_{steps}"] = ratio
        report[f"error_{steps}"] = error
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, nargs="+", default=[6], help="Modes per spatial order")
    parser.add_argument("--divisions", type=int, default=0, help="0 nodes, 1 mean, 2 four patches")
    parser.add_argument("--audit", action="store_true", help="Include the independent real ring")
    args = parser.parse_args()
    full = modes(max(args.count), args.divisions)
    for count in args.count:
        ring = full.truncate(count)
        s, shot, report = base.solve(ring.nominal)
        paths = arcs(s, shot)
        matrices, results, frozen = blocks(ring, s, shot, paths, base.HZ)
        print("modes, contacts, axial μm", count, len(ring.nominal.area), report["axial_um"])
        for r, (a, b) in enumerate(zip(results, frozen, strict=True)):
            print(
                f"{r}/{r + 4} rho={a.rho:.10f} one={a.one:.10f} two={a.two:.10f} "
                f"fixed={a.fixed:.10f} impulse={a.impulse:.10f} frozen={b.one:.10f}"
            )
        if args.audit:
            check = audit(
                ring, s, shot, paths, base.HZ, matrices, results, newmark_steps=[512, 2048, 8192]
            )
            print(" ".join(f"{k}={v:.12g}" for k, v in check.items()))


if __name__ == "__main__":
    main()
