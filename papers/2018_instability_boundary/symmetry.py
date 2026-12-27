"""八叶盘空间对称破缺 / Continue T-periodic orbits from the (2,6) transverse crossing.

Joints 0 and 2 split their opening phases. Joints 1 and 3 may also split.
The pattern repeats after four sectors. Contact events may overlap and wrap.
"""

from math import atan2, pi, tau

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

from papers.disk import geometry, modes

from .bloch import ALPHA, BETA, KN, PAPER, Pair, Ring, normal_modes


class SplitOrbit:
    """法向轨道打靶 / Unknowns (q, q', cosφ, −sinφ, p, contact times).

    Contact groups are ordered by representative joint [1,0,2] or [1,0,2,3].
    Each has an opening and a closure time. The first opening sets the time origin."""

    def __init__(self, families, frequency=3140, split_odd=False):
        if not 0 < frequency < np.inf:
            raise ValueError("positive frequency required")
        self.families, self.frequency = families, frequency
        a, b, c = [families[k] for k in (0, 4, 2)]
        self.split_odd = split_odd
        self.joints = np.tile([1, 0, 2, 3 if split_odd else 0], 2)
        bands = [a, b, c] + ([c] if split_odd else [])
        lam = np.concatenate([mode.lam for mode in bands])
        n = self.n = len(lam)
        self.count, self.size = len(c.lam), 2 * n + 3
        # Orthonormal under the sector mean: constant, EO4, cos(πj/2), sin(πj/2).
        r = np.sqrt(2)
        basis = np.array([[1, -1, 0, r], [1, 1, r, 0], [1, 1, -r, 0], [1, -1, 0, -r]])
        self.B = np.hstack([np.outer(col[: len(bands)], m.jump) for col, m in zip(basis.T, bands)])
        w = tau * frequency
        scale = 1e6 / w**2
        self.W = scale * self.B.T * np.bincount(self.joints) / 8
        A = self.free = np.zeros((2 * n + 3, 2 * n + 3))
        A[:n, n : 2 * n] = np.eye(n)
        A[n : 2 * n, :n] = -np.diag(lam / w**2)
        A[n : 2 * n, n : 2 * n] = -np.diag((ALPHA + BETA * lam) / w)
        A[n : 2 * n, -3] = scale * np.concatenate([mode.force for mode in bands])
        A[-3, -2], A[-2, -3] = 1, -1
        eye = np.eye(len(A))
        self.pressure = eye[-1] + KN * self.B @ eye[:n]

    def matrix(self, active):
        """N−p = k_n B q when closed and −p when open."""
        n = self.n
        A = self.free.copy()
        A[n : 2 * n, :n] -= KN * (self.W * active) @ self.B
        A[n : 2 * n, -1] += self.W @ (~active)
        return A

    def predict(self, split, *, long=True):
        """Lift the critical cosine mode into an initial trajectory with e₂−e₁=split."""
        if not 0 < split < pi:
            raise ValueError("positive split below π required")
        base = Pair(self.families, self.frequency, 0)
        transverse = Pair(self.families, self.frequency, 2)
        lo, hi = (1.5, 2.9) if long else (0.5, 1.5)
        d = brentq(lambda x: transverse.rho(x) - 1, lo, hi)
        o = base.orbit(d)
        initial = np.r_[o.state, np.cos(o.phase), -np.sin(o.phase), o.p]
        end = expm(d * base.outside) @ initial
        v0 = base.B[1] @ initial[base.n : 2 * base.n]
        vd = base.B[1] @ end[base.n : 2 * base.n]

        # Even joints lift at π. On the symmetric orbit the cosine mode acts only there.
        n, m = self.n, self.count
        ix = np.r_[2 * m : 3 * m, n + 2 * m : n + 3 * m]
        opened = self.matrix(np.isin(np.arange(len(self.B)), [0, 3]))[np.ix_(ix, ix)]
        closed = self.matrix(np.ones(len(self.B), bool))[np.ix_(ix, ix)]
        flight = expm(opened * d)
        vals, vecs = np.linalg.eig(expm(closed * (tau - d)) @ flight)
        j = np.argmin(abs(vals - 1))
        if abs(vals[j] - 1) > 1e-8:
            raise ArithmeticError("the transverse crossing is not a +1 multiplier")
        v = vecs[:, j].real
        b = self.B[1, 2 * m : 3 * m]
        # δt = −Bδq/(Bq'). e₁ moves by −split/2, e₂ by +split/2.
        v *= v0 * split / (2 * b @ v[:m])
        w = flight @ v
        delay = 2 * b @ w[:m] / vd
        y = np.empty((2, n))
        y[:, : 2 * m] = o.state.reshape(2, -1)
        y[:, 2 * m : 3 * m] = (expm(closed * (pi - d)) @ w).reshape(2, m)
        if self.split_odd:
            # Also separate the sine pattern. Shift the first odd opening to zero.
            q = expm(-0.5 * split * base.inside) @ initial
            y[:, : 2 * m] = q[:-3].reshape(2, -1)
            y[:, 3 * m :] = v.reshape(2, m)
            d1, d2 = d + (split - delay) / 2, d + (split + delay) / 2
            return np.r_[y.ravel(), q[-3:], d1, pi, pi + d1, pi + split, pi + d2, split, d2]
        return np.r_[
            y.ravel(),
            initial[-3:],
            d,
            pi - split / 2,
            pi + d - delay / 2,
            pi + split / 2,
            pi + d + delay / 2,
        ]

    def arcs(self, x):
        """Sort actual times, including overlaps of even and odd separation."""
        times = np.r_[0.0, x[self.size :]]
        width = times[1::2] - times[::2]
        if not np.all((width > 0) & (width < tau)):
            raise ValueError("invalid opening and closure times")
        times %= tau
        order = np.argsort(times, kind="stable")
        active = times[::2] < times[1::2]
        for i, j in enumerate(order):
            active[j // 2] ^= True
            end = order[i + 1] if i + 1 < len(order) else 0
            length = (times[end] if end else tau) - times[j]
            yield j, end, active.copy(), length

    def equations(self, x, *, split=None, preload=None):
        """Full shooting residual and analytic event-time derivatives."""
        if (split is None) == (preload is None):
            raise ValueError("fix either opening split or preload")
        n = self.n
        eye = np.eye(len(x))
        s = self.size
        times = np.vstack((np.zeros(len(x)), eye[s:]))
        z, J = x[:s], eye[:s]
        r = np.empty_like(x)
        jac = np.empty_like(eye)
        for i, k, active, h in self.arcs(x):
            surface = self.pressure[i // 2]
            r[2 * n + i] = surface @ z
            jac[2 * n + i] = surface @ J
            A = self.matrix(active)
            T = expm(h * A)
            z = T @ z
            J = T @ J + np.outer(A @ z, times[k] - times[i])
        r[: 2 * n] = z[: 2 * n] - x[: 2 * n]
        jac[: 2 * n] = J[: 2 * n] - eye[: 2 * n]
        r[-2] = (x[s - 3 : s - 1] @ x[s - 3 : s - 1] - 1) / 2
        jac[-2] = x[s - 3 : s - 1] @ eye[s - 3 : s - 1]
        if split is not None:
            r[-1] = x[s + 3] - x[s + 1] - split
            jac[-1] = eye[s + 3] - eye[s + 1]
        else:
            r[-1] = x[s - 1] - preload
            jac[-1] = eye[s - 1]
        return r, jac

    def correct(self, seed, **target):
        """Newton correction without prescribing a contact order."""
        x = seed.copy()
        for _ in range(12):
            r, j = self.equations(x, **target)
            if max(abs(r)) < 2e-13:
                self.check(x)
                return x
            x -= np.linalg.solve(j, r)
        raise ArithmeticError("asymmetric orbit correction failed")

    def check(self, x, samples=128):
        """Reject grazing, wrong crossing directions, and sampled extra events."""
        z = x[: self.size]
        if samples < 2 or z[-1] <= 0:
            raise ValueError("positive preload and at least two sample intervals required")
        for i, _, active, h in self.arcs(x):
            group = i // 2
            sign = np.where(active, 1, -1)
            if sign[group] * (self.B[group] @ z[self.n : 2 * self.n]) <= 0:
                raise ArithmeticError("incorrect event direction")
            step = expm(self.matrix(active) * (h / samples))
            for j in range(samples):
                z = step @ z
                if j + 1 < samples and min(sign * (self.pressure @ z)) <= 0:
                    raise ArithmeticError("additional contact event")

    def trace(self, *, long=True):
        """Use the opening-time difference to avoid reconvergence to the original orbit."""
        path = []
        for split in np.r_[0.005, 0.01, 0.025, 0.05 * np.arange(1, 33 if long else 15)]:
            if len(path) < 2:
                seed = self.predict(split, long=long)
            else:
                (a, x), (b, y) = path[-2:]
                seed = y + (y - x) * ((split - b) / (b - a))
            z = self.correct(seed, split=split)
            path.append((split, z))
        return path

    def state(self, x):
        """Lift a reduced solution to mass-normalized eight-sector ring coordinates."""
        wave = [0, 1, 3, 6] if self.split_odd else [0, 1, 3]
        q = np.zeros((2, 8, self.count))
        q[:, wave] = np.sqrt(8) * x[: 2 * self.n].reshape(2, -1, self.count)
        return q.ravel(), atan2(-x[self.size - 2], x[self.size - 3])

    def monodromy(self, x, ring):
        """Include every circumferential perturbation, including unforced orders."""
        M = np.eye(2 * ring.n)
        for _, _, active, length in self.arcs(x):
            M = ring.flow(active[self.joints], length) @ M
        return M


def verify(model, x, ring):
    """Independent eight-contact trajectory and directional return check."""
    z, phase = model.state(x)
    p = x[model.size - 1]
    M = model.monodromy(x, ring)
    vals, vecs = np.linalg.eig(M)
    i = np.argmax(abs(vals))
    v = vecs[:, i].real
    v /= np.linalg.norm(v)
    eps = 1e-5
    response = (ring.direct(z + eps * v, p, phase) - ring.direct(z - eps * v, p, phase)) / (2 * eps)
    t = np.linspace(0, tau, 2049)
    traj = ring.direct(z, p, phase, samples=t)
    y = ring.B @ traj[: ring.n]
    return dict(
        modes=model.count,
        pattern="both" if model.split_odd else "even",
        p_N=p,
        split_rad=x[model.size + 3] - x[model.size + 1],
        residual=max(abs(model.equations(x, preload=p)[0])),
        closure=max(abs(traj[:, -1] - z)),
        action_error=np.linalg.norm(response - M @ v),
        even_difference_um=max(abs(y[0] - y[2])),
        odd_difference_um=max(abs(y[1] - y[3])),
        rho=max(abs(vals)),
        unstable_count=np.sum(abs(vals) > 1 + 1e-7),
        dominant_real=vals[i].real,
        dominant_imag=abs(vals[i].imag),
    )


def align(ring, state, p, phase, reference):
    """Compare at identical forcing phase modulo spatial rotations and reflections.

    A shift by an odd number of sectors reverses the excitation, requiring a
    half-period time shift. Rotations of one solution are not new branches.
    """
    t = (reference - phase + np.arange(2) * pi) % tau
    order = np.argsort(t)
    y = ring.direct(state, p, phase, samples=t[order])[:, order]
    modes = y.reshape(2, 8, -1, 2)
    candidates = []
    for k in range(8):
        for sign in (1, -1):
            ix = (k + sign * np.arange(8)) % 8
            Q = ring.R.T @ ring.R[ix]
            candidates.append((Q @ modes[:, :, :, k % 2]).ravel())
    return np.array(candidates)


def capture(ring, p, targets, start, amplitude, periods, *, rtol=1e-10):
    """Phase-locked DOP853 from a deterministic perturbation, with no resets."""
    metric = np.r_[np.sqrt(ring.K), np.ones(ring.n)]
    base, reference = targets["alternating"]
    norm = np.linalg.norm(metric * base)
    refs = {name: align(ring, z, p, phase, reference) for name, (z, phase) in targets.items()}
    perturbation = np.random.default_rng(43).standard_normal(base.shape) / metric
    perturbation *= norm * amplitude / np.linalg.norm(metric * perturbation)
    initial = refs[start][0] + perturbation
    sample = tau * np.arange(periods + 1)
    history = ring.direct(
        initial, p, reference, samples=sample, periods=periods, rtol=rtol, atol=rtol / 100
    )
    distances = {}
    for name, candidates in refs.items():
        delta = [
            np.linalg.norm(metric[:, None] * (history - z[:, None]), axis=0) for z in candidates
        ]
        distances[name] = np.min(delta, axis=0) / norm
    return [
        dict(start=start, rtol=rtol, cycle=i, **{k: v[i] for k, v in distances.items()})
        for i in range(periods + 1)
    ]


def coexistence(model, ring, branches):
    """Resolve a narrow coexistence window relative to this reduction's own crossing."""
    pair = Pair(model.families, model.frequency, 2)
    base = Pair(model.families, model.frequency, 0)
    d = brentq(lambda t: pair.rho(t) - 1, 0.5, 1.5)
    critical = base.orbit(d).p
    p = critical + 1e-5
    alternating = base.at_preload(p, 0.8, 1.2)
    rho = max(Pair(model.families, model.frequency, r).rho(alternating.d) for r in range(3))
    for side, branch in branches:
        for (_, x), (_, y) in zip(branch, branch[1:]):
            a, b = x[model.size - 1], y[model.size - 1]
            if (p - a) * (p - b) < 0:
                seed = x + (y - x) * ((p - a) / (b - a))
                z = model.correct(seed, preload=p)
                yield dict(
                    side=side, critical_N=critical, alternating_rho=rho, **verify(model, z, ring)
                )


def study(families, f=3140, p=0.16, *, curves=None, narrow=None):
    """Trace both families from the longer opening arc and correct at the same pressure."""
    ring = Ring(families, f)
    o = Pair(families, f, 0).at_preload(p, 0.6, 2.6)
    base = np.zeros((2, ring.n))
    base[:, : len(o.state) // 2] = np.sqrt(8) * o.state.reshape(2, -1)
    targets = {"alternating": (base.ravel(), o.phase)}
    checks = []
    for split_odd in (False, True):
        model = SplitOrbit(families, f, split_odd)
        path = model.trace()
        branches = [("long", path)]
        if curves is not None or (split_odd and narrow is not None):
            branches.append(("short", model.trace(long=False)))
        if split_odd and narrow is not None:
            narrow.extend(coexistence(model, ring, branches))
        if curves is not None:
            for side, branch in branches:
                for h, z in branch:
                    curves.append(
                        dict(
                            pattern="both" if split_odd else "even",
                            side=side,
                            split_rad=h,
                            p_N=z[model.size - 1],
                        )
                    )
        seed = min(path, key=lambda t: abs(t[1][model.size - 1] - p))[1]
        # 网格细化会移动同一解支 / Keep the final preload increments below 0.003 N.
        start = seed[model.size - 1]
        x = seed
        for pressure in np.linspace(start, p, 2 + int(abs(p - start) / 0.003))[1:]:
            x = model.correct(x, preload=pressure)
        check = verify(model, x, ring)
        checks.append(check)
        targets[check["pattern"]] = model.state(x)
    return ring, targets, checks


def refinement():
    """Separate a fixed frequency comparison from a fixed open-mode detuning."""
    for split in (1, 2, 3):
        families = normal_modes(8, split=split)
        fn = np.sqrt(families[4].lam[0]) / tau
        if split == 1:
            detuning = 3140 - fn
        f = fn + detuning
        _, _, (even, both) = study(families, f)

        def alternating(hz, lo, hi):
            o = Pair(families, hz, 0).at_preload(0.16, lo, hi)
            return max(Pair(families, hz, r).rho(o.d) for r in range(3))

        yield dict(
            split=split,
            open_Hz=fn,
            shifted_Hz=f,
            fixed_rho=alternating(3140, 0.6, 2.6) if split == 1 else alternating(3140, 2.75, 3.1),
            shifted_rho=alternating(f, 0.6, 2.6),
            even_rho=even["rho"],
            both_rho=both["rho"],
            even_difference_um=even["even_difference_um"],
            both_difference_um=both["even_difference_um"],
            closure=max(even["closure"], both["closure"]),
            action_error=max(even["action_error"], both["action_error"]),
        )
        modes.cache_clear()
        geometry.cache_clear()


def draw(curves, ring, targets):
    from papers.output import plot, save

    fig, axes = plot(rows=2)
    for ax, side in zip(axes[0], ("long", "short")):
        for pattern, label in (("even", "Even joints split"), ("both", "Both split")):
            rows = [r for r in curves if r["pattern"] == pattern and r["side"] == side]
            ax.plot([r["split_rad"] for r in rows], [r["p_N"] for r in rows], label=label)
        ax.set(
            title=f"From the {side} opening arc",
            xlabel="Opening phase difference (rad)",
            ylabel="Preload (N)",
        )
        ax.ticklabel_format(axis="y", useOffset=False)
    axes[0, 0].axhline(0.16, ls="--", color="gray", lw=1)
    axes[0, 0].legend()
    # Compare at a common forcing phase, not each solution's own first lift-off.
    t = np.linspace(0, tau, 1025)
    for ax, name in zip(axes[1], ("even", "both")):
        state, phase = targets[name]
        z = align(ring, state, 0.16, phase, 0)[0]
        y = ring.B @ ring.direct(z, 0.16, 0, samples=t)[: ring.n]
        for j in range(4):
            ax.plot(t, y[j], label=f"j = {j}", ls="--" if j >= 2 else "-")
        ax.axhline(-0.16 / KN, color="grey", ls=":")
        ax.set(
            title="Only even joints split" if name == "even" else "Both split",
            xlabel="Forcing phase (rad)",
            ylabel="Normal jump (µm)",
        )
    axes[1, 0].legend(ncol=2)
    save(PAPER, "symmetry", fig)


def attraction(ring, targets):
    from papers.output import plot, save, table

    fig, axes = plot()
    records = []
    for ax, (start, amp, n) in zip(axes, (("both", 1e-4, 300), ("alternating", 1e-3, 800))):
        for rtol in (1e-9, 1e-11):
            rows = capture(ring, 0.16, targets, start, amp, n, rtol=rtol)
            records.extend(rows)
            table(PAPER, "symmetry_capture", records)
            print(start, rtol, "final relative distance", rows[-1]["both"], flush=True)
        for name in targets:
            ax.semilogy([r[name] for r in rows], label=name)
        ax.set(
            title=f"Start near {start} / {amp:g}",
            xlabel="Forcing cycles",
            ylabel="Relative distance",
        )
    axes[1].legend()
    save(PAPER, "symmetry_capture", fig)


def main():
    import argparse

    from papers.output import table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", action="store_true", help="also integrate 2200 forcing periods"
    )
    parser.add_argument("--refine", action="store_true", help="also check three H8 meshes")
    args = parser.parse_args()
    checks, curves, narrow = [], [], []
    for count in (1, 8, 22):
        ring, targets, rows = study(
            normal_modes(count), curves=curves if count == 22 else None, narrow=narrow
        )
        print(count, "normal modes / split orbit radii", [r["rho"] for r in rows], flush=True)
        checks.extend(rows)
    table(PAPER, "symmetry_checks", checks)
    table(PAPER, "symmetry_branches", curves)
    table(PAPER, "symmetry_coexistence", narrow)
    draw(curves, ring, targets)
    if args.capture:
        attraction(ring, targets)
    if args.refine:
        table(PAPER, "symmetry_mesh", list(refinement()))


if __name__ == "__main__":
    main()
