"""四周期切支 / Follow a 4T orbit independently from both flips on branch A."""

import argparse
from dataclasses import replace
from math import tau

import numpy as np
from scipy.linalg import block_diag, expm

from nhp.continuation.section import correct_section, locate_section, trace_sections
from nhp.forces.events import closed_windows
from nhp.forces.jenkins_tangent import TangentError
from nhp.harmonic.distributed import JenkinsBalance

from .normal_shooting import Shooting
from .period_doubling import TwoPeriod, quadrature
from .stiffness import OVERLAP, PAPER, specimen, stiffness_events

TARGETS = (11.5, 11.75, 11.865, 12, 20, 29.1, 29.2)


def parent_flips(shot):
    """Rebuild the two 2T critical states from the open linear response."""
    ends = []
    normal = np.zeros_like(shot.seed)
    normal[-1] = 1
    for k in (8.0, 9.0):
        z = shot.seed.copy()
        z[-1] = np.log(k)
        ends.append(correct_section(shot.linearize, z, normal))
    [(_, flip)] = shot.flips(ends)
    two = TwoPeriod(shot)
    path = two.follow(two.start(flip), 29.4, 0.05)
    rows = [two.measure(p) for p in path]
    return [p for label, p in two.flips(path, rows)]


class FourPeriod:
    """X=(x₀,x₁,x₂,x₃). Solve P(xⱼ)=xⱼ₊₁, with cyclic indexing."""

    def __init__(self, shot):
        self.shot = shot
        self.n = 2 * shot.n
        self.eye = np.eye(self.n)
        self.shift = np.roll(np.eye(4 * self.n), -self.n, axis=0)

    def quarters(self, z, *, keep=False):
        x = z[:-1].reshape(4, self.n)
        runs = [self.shot.integrate(np.r_[a, z[-1]], keep=keep) for a in x]
        return x, np.stack([p for p, _ in runs]), [arcs for _, arcs in runs]

    def linearize(self, z):
        x, y, _ = self.quarters(z)
        r = y[:, :, 0] - np.roll(x, -1, axis=0)
        jac = block_diag(*y[:, :, 1:-1]) - self.shift
        return r.ravel(), jac, y[:, :, -1].ravel()

    def start(self, flip, amplitude):
        """反对称方向 (v,w,−v,−w) with Φ₀v=w and Φ₁w=−v."""
        a, b, p, q, _, _ = TwoPeriod(self.shot).halves(flip.state)
        phi = q[:, 1:-1] @ p[:, 1:-1]
        _, s, vh = np.linalg.svd(phi + self.eye)
        if s[-1] > 1e-7 or s[-2] < 1e-6 or not 0 < amplitude < np.inf:
            raise ValueError("Need a simple −1 multiplier and positive seed amplitude")
        v = vh[-1]
        w = p[:, 1:-1] @ v
        d = np.r_[v, w, -v, -w, 0.0]
        d *= 2 / np.linalg.norm(d)
        seed = np.r_[a, b, a, b, flip.state[-1]] + amplitude * d
        return correct_section(self.linearize, seed, d)

    def observe(self, arcs, k, ports, h):
        """Independent variational flow and Fourier projection over four periods."""
        shot = self.shot
        s, w = quadrature(h)
        coeff = np.zeros((h + 1, len(ports)), complex)
        exact = self.eye
        for j, segment in enumerate(arcs):
            for left, right, active, sol in segment:
                L = shot.A.copy()
                L[:, : shot.n] -= k * (shot.Q * active) @ shot.B
                exact = expm((right - left) * L) @ exact
                theta = 0.5 * (left + right) + 0.5 * (right - left) * s
                x = sol(theta).reshape(self.n, -1, len(s))[: shot.n, 0]
                gaps = shot.B @ x + shot.delta[:, None]
                if np.any(np.where(active[:, None], -gaps, gaps) > 1e-9):
                    raise ArithmeticError("Missed a contact switch")
                phase = np.exp(-0.25j * np.outer(np.arange(h + 1), theta + j * tau))
                coeff += (right - left) / (4 * tau) * phase @ (w * (ports @ x)).T
        coeff[0] *= 0.5
        return coeff, exact

    def measure(self, p, *, check=False):
        x, y, arcs = self.quarters(p.state, keep=True)
        d1, d2 = (np.linalg.norm(x - np.roll(x, j, axis=0)) / 4 for j in (1, 2))
        if min(d1, d2) < 1e-6:
            raise ArithmeticError("Repeated T or 2T solution")
        k = np.exp(p.state[-1])
        coeff, exact = self.observe(arcs, k, self.shot.B[:1], 4)
        amplitude = abs(coeff[[1, 2, 4], 0])
        phi = np.linalg.multi_dot(y[::-1, :, 1:-1])
        ev = np.linalg.eigvals(phi)
        error = np.max(abs(phi - exact))
        if not error < 1e-7:
            raise ArithmeticError("Inconsistent variational flow")
        # The signed minimum singular value avoids determinant scaling.
        plus = phi + self.eye
        test = np.linalg.slogdet(plus)[0] * np.linalg.svd(plus, compute_uv=False)[-1]
        replay = None
        if check:
            direct = self.shot.direct(np.r_[x[0], p.state[-1]], periods=4)
            replay = np.max(abs(direct - np.roll(x, -1, axis=0)))
            if not replay < 1e-7:
                raise ArithmeticError(f"Unresolved 4T replay ({replay:g} µm)")
        return dict(
            kn=k,
            quarter_um=amplitude[0],
            half_um=amplitude[1],
            drive_um=amplitude[2],
            diff_T_um=d1,
            diff_2T_um=d2,
            radius=max(abs(ev)),
            flip_test=test,
            to_minus_one=min(abs(ev + 1)),
            switches=sum(len(a) - 1 for a in arcs),
            flow_error=error,
            residual_um=np.max(abs(y[:, :, 0] - np.roll(x, -1, axis=0))),
            replay_um=replay,
        )

    def follow(self, first, side, step):
        """For this specimen both directions cross the same fixed stiffness sections."""
        stop = np.log(TARGETS[-1] if side > 0 else TARGETS[0])
        path = list(
            trace_sections(
                self.linearize, first, lambda p: side * (p.state[-1] - stop) >= 0, step=step
            )
        )
        if any(side * p.tangent[-1] <= 0 for p in path) or np.any(
            np.diff([side * p.state[-1] for p in path]) <= 0
        ):
            raise ArithmeticError("A turn invalidates the monotone section comparison")
        targets = list(stiffness_events(self.linearize, path, TARGETS))
        if len(targets) != len(TARGETS):
            raise ArithmeticError("Missing a fixed stiffness section")
        # Insert re-solved targets before checking signs. Two flips can hide in one step.
        nodes = sorted(path + [p for label, p in targets], key=lambda p: side * p.state[-1])
        rows = [self.measure(p) for p in nodes]
        events = list(targets)
        for i, (a, b) in enumerate(zip(rows, rows[1:])):
            if a["flip_test"] * b["flip_test"] < 0:
                p = locate_section(
                    self.linearize, nodes[i], nodes[i + 1], lambda p: self.measure(p)["flip_test"]
                )
                events.append(("flip", p))
        return rows, sorted(events, key=lambda event: event[1].state[-1])


def phase_distance(p, q):
    """The four cyclic shifts of a 4T orbit represent one physical solution."""
    x, y = (z.state[:-1].reshape(4, -1) for z in (p, q))
    return min(np.max(abs(x - np.roll(y, j, axis=0))) for j in range(4))


def estimated_radius(shot, k, normal):
    """Estimate stability from the HB contact times. φ=θ/4, so Δθ=4Δφ."""
    phases = [0.0, tau]
    switches = 0
    for z in normal.T:
        windows, full = closed_windows(np.column_stack((z.real, -z.imag)))
        if not full:
            phases.extend(a % tau for window in windows for a in window)
            switches += 2 * len(windows)
    phases = np.unique(phases)
    phi = np.eye(2 * shot.n)
    for left, right in zip(phases, phases[1:]):
        mid = 0.5 * (left + right)
        active = (np.exp(1j * mid * np.arange(len(normal))) @ normal).real > 0
        L = shot.A.copy()
        L[:, : shot.n] -= k * (shot.Q * active) @ shot.B
        phi = expm(4 * (right - left) * L) @ phi
    return max(abs(np.linalg.eigvals(phi))), switches


def harmonic_check(eq, point, h):
    """以已知时域解为初值 / Check truncation at a known 4T section."""
    if type(h) is not int or h < 4:
        raise ValueError("The forcing at 106 Hz requires at least four harmonics")
    k = np.exp(point.state[-1])
    (frame, _), model = specimen(1, mu=0)
    data = [frame.direct(j * tau * model.ref / 4) for j in range(h + 1)]
    G = np.array([a[:-1, :-1] for a in data])
    free = np.zeros((h + 1, G.shape[1]), complex)
    free[0, ::3] = OVERLAP
    free[4] = data[4][:-1, -1]
    law = replace(model.law, preload=0, kn=k, samples=max(512, 2 * h + 1))
    hb = JenkinsBalance(G, free, model.surf.area, law)
    _, _, arcs = eq.quarters(point.state, keep=True)
    seed, _ = eq.observe(arcs, k, frame.ports[:-1].toarray(), h)
    seed[0, ::3] += OVERLAP
    row = dict(
        kn=k,
        order=h,
        status="failed",
        failure="",
        residual_um=None,
        odd_um=None,
        quarter_um=None,
        quarter_ref_um=abs(seed[1, 0]),
        switches=None,
        estimated_radius=None,
    )
    try:
        orbit, lin = hb.newton(seed.reshape(h + 1, -1, 3), with_tangent=True, limit=20)
    except (ArithmeticError, TangentError) as exc:
        return dict(row, failure=str(exc))
    z = orbit.displacement
    row.update(residual_um=np.max(abs(lin.residual)), odd_um=np.linalg.norm(z[1::2]))
    if row["odd_um"] < 1e-6:
        return dict(row, status="repeated")
    rho, switches = estimated_radius(eq.shot, k, z[:, :, 0])
    return dict(
        row, status="4T", quarter_um=abs(z[1, 0, 0]), switches=switches, estimated_radius=rho
    )


def study(step=0.05, panels=64, orders=()):
    if not 0 < step < 1 or any(type(h) is not int or h < 4 for h in orders):
        raise ValueError("Need a step in (0,1) and harmonic orders >= 4")
    eq = FourPeriod(Shooting(panels, extrema=True))
    low, high = parent_flips(eq.shot)
    print("Parent 2T flips", np.exp(low.state[-1]), np.exp(high.state[-1]), flush=True)
    forward, left = eq.follow(eq.start(low, 0.02), 1, step)
    print("From lower stiffness", len(forward), "points", flush=True)
    reverse, right = eq.follow(eq.start(high, 0.001), -1, step)
    print("From higher stiffness", len(reverse), "points", flush=True)
    events = []
    for (a, p), (b, q) in zip(left, right, strict=True):
        diff = phase_distance(p, q)
        if a != b or abs(np.exp(p.state[-1]) - np.exp(q.state[-1])) > 1e-7 or diff > 1e-7:
            raise ArithmeticError("Unmatched forward and reverse sections")
        for side, point in (("forward", p), ("reverse", q)):
            row = eq.measure(point, check=True)
            if a == "flip" and row["to_minus_one"] > 1e-7:
                raise ArithmeticError("Missing the −1 multiplier")
            events.append(dict(side=side, event=a, phase_error_um=diff, **row))
        print(a, events[-1]["kn"], events[-1]["radius"], diff, flush=True)

    # Local fixed-k correction around the short stable interval.
    focus = []
    for k in np.arange(11847, 11888) / 1000:
        p = min(left, key=lambda item: abs(np.exp(item[1].state[-1]) - k))[1]
        z = p.state.copy()
        z[-1] = np.log(k)
        normal = np.zeros_like(z)
        normal[-1] = 1
        point = correct_section(eq.linearize, z, normal)
        focus.append(eq.measure(point))
    checks = [
        harmonic_check(eq, p, h)
        for label, p in left
        if label in ("k=11.75", "k=11.865", "k=29.2")
        for h in orders
    ]
    return forward, reverse, events, focus, checks


def main():
    from papers.output import plot, save, table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--panels", type=int, default=64)
    parser.add_argument("--orders", type=int, nargs="+", default=[])
    forward, reverse, events, focus, checks = study(**vars(parser.parse_args()))
    table(PAPER, "period_four", events)
    if checks:
        table(PAPER, "period_four_hb", checks)
    for name, rows in (("forward", forward), ("reverse", reverse), ("focus", focus)):
        table(PAPER, "period_four_" + name, rows)
    fig, (left, right) = plot()
    for rows, label, style in [(forward, "Forward", "-"), (reverse, "Reverse", "--")]:
        left.plot([r["kn"] for r in rows], [r["quarter_um"] for r in rows], style, label=label)
    for r in events:
        if r["side"] == "forward" and r["event"] == "flip":
            left.scatter(r["kn"], r["quarter_um"], color="black", zorder=4)
            if focus[0]["kn"] < r["kn"] < focus[-1]["kn"]:
                right.axvline(r["kn"], color="0.5", ls=":")
    right.plot([r["kn"] for r in focus], [r["radius"] for r in focus], "o-", ms=3)
    right.axhline(1, color="black", ls="--")
    left.set(title="4T branch", ylabel="26.5 Hz amplitude (µm)")
    left.legend()
    right.set(title="Narrow stable interval", ylabel="Spectral radius")
    for ax in (left, right):
        ax.set_xlabel("Normal stiffness (N/µm)")
    save(PAPER, "period_four", fig)


if __name__ == "__main__":
    main()
