"""倍周期分支 / Two-point shooting and half-frequency harmonic balance at 106 Hz."""

import argparse
from dataclasses import replace
from functools import lru_cache
from math import tau

import numpy as np

from nhp.continuation.section import correct_section, locate_section, trace_sections
from nhp.forces.jenkins_tangent import TangentError
from nhp.harmonic.distributed import JenkinsBalance
from nhp.harmonic.jenkins import pairs, phasors

from .normal_shooting import STOP, Shooting
from .stiffness import OVERLAP, PAPER, specimen, stiffness_events


@lru_cache(maxsize=8)
def quadrature(h):
    return np.polynomial.legendre.leggauss(max(48, 2 * h + 1))


class TwoPeriod:
    """P(a)=b, P(b)=a. The pair (b,a) is the same orbit shifted by T."""

    def __init__(self, shot):
        self.shot = shot
        self.eye = np.eye(2 * shot.n)

    def halves(self, z, *, keep=False):
        a, b = np.split(z[:-1], 2)
        p, first = self.shot.integrate(np.r_[a, z[-1]], keep=keep)
        q, second = self.shot.integrate(np.r_[b, z[-1]], keep=keep)
        return a, b, p, q, first, second

    def linearize(self, z):
        a, b, p, q, _, _ = self.halves(z)
        jac = np.block([[p[:, 1:-1], -self.eye], [-self.eye, q[:, 1:-1]]])
        return np.r_[p[:, 0] - b, q[:, 0] - a], jac, np.r_[p[:, -1], q[:, -1]]

    def predictor(self, flip, amplitude):
        """沿反对称模态离开 T 支。Use a section that excludes all repeated T orbits."""
        phi = self.shot.integrate(flip.state)[0][:, 1:-1]
        _, s, vh = np.linalg.svd(phi + self.eye)
        if s[-1] > 1e-7 or s[-2] < 1e-6 or not 0 < amplitude < np.inf:
            raise ValueError("Need a simple −1 multiplier and positive seed amplitude")
        v = vh[-1]
        d = np.r_[v, -v, 0.0]
        x = flip.state[:-1]
        return np.r_[x, x, flip.state[-1]] + amplitude * d, d

    def start(self, flip, amplitude=0.02):
        return correct_section(self.linearize, *self.predictor(flip, amplitude))

    def project(self, arcs, ports, h):
        """Project physical ports after integration. Fundamental phase φ = θ/2."""
        s, w = quadrature(h)
        coeff = np.zeros((h + 1, len(ports)), complex)
        for j, segment in enumerate(arcs):
            for left, right, closed, sol in segment:
                theta = 0.5 * (left + right) + 0.5 * (right - left) * s
                x = sol(theta).reshape(2 * self.shot.n, -1, len(s))[: self.shot.n, 0]
                gaps = self.shot.B @ x + self.shot.delta[:, None]
                if np.any(np.where(closed[:, None], -gaps, gaps) > 1e-9):
                    raise ArithmeticError("Missed a contact switch in the 2T orbit")
                phase = np.exp(-0.5j * np.outer(np.arange(h + 1), theta + j * tau))
                coeff += (right - left) / (2 * tau) * phase @ (w * (ports @ x)).T
        coeff[0] *= 0.5
        return coeff

    def measure(self, p, *, check=False):
        a, b, u, v, first, second = self.halves(p.state, keep=True)
        diff = np.linalg.norm(a - b) / 2
        if diff < 1e-6:
            raise ArithmeticError("Collapsed onto a T-periodic orbit")
        amplitude = abs(self.project((first, second), self.shot.B[:1], 2)[:, 0])
        monodromy = v[:, 1:-1] @ u[:, 1:-1]
        replay = None
        if check:
            actual = self.shot.direct(np.r_[a, p.state[-1]], periods=2)
            replay = np.max(abs(actual - [b, a]))
            if not replay < 1e-7:
                raise ArithmeticError(f"Unresolved 2T replay ({replay:g} µm)")
        return dict(
            kn=np.exp(p.state[-1]),
            half_um=amplitude[1],
            drive_um=amplitude[2],
            residual_um=p.residual,
            radius=np.max(abs(np.linalg.eigvals(monodromy))),
            flip_test=np.linalg.det(monodromy + self.eye),
            asymmetry_um=diff,
            switches=len(first) + len(second) - 2,
            replay_um=replay,
            odd_um=None,
            defect_um=None,
        )

    def follow(self, start, stop, step):
        return list(
            trace_sections(self.linearize, start, lambda p: p.state[-1] >= np.log(stop), step=step)
        )

    def match(self, path, end):
        """Compare the reverse launch to the forward branch on the same stiffness plane."""
        p = locate_section(self.linearize, *path[-2:], lambda p: p.state[-1] - end.state[-1])
        x, y = p.state[:-1], end.state[:-1]
        error = min(np.max(abs(x - y)), np.max(abs(x - np.roll(y, len(y) // 2))))
        if not error < 1e-7:
            raise ArithmeticError("The two shooting launches did not meet")
        return error

    def flips(self, path, rows):
        for i, (a, b) in enumerate(zip(rows, rows[1:])):
            if a["flip_test"] * b["flip_test"] < 0:
                p = locate_section(
                    self.linearize, path[i], path[i + 1], lambda p: self.measure(p)["flip_test"]
                )
                yield "flip", p


class HalfFrequency:
    """53 Hz grid, force at h=2. Odd coefficients break the one-period symmetry."""

    def __init__(self, h):
        if type(h) is not int or h < 2:
            raise ValueError("The drive requires harmonic 2")
        (frame, _), model = specimen(1, mu=0)
        self.h, self.frame, self.area = h, frame, model.surf.area
        self.omega = tau * model.ref / 2
        self.ports = frame.ports[:-1].toarray()
        self.law = replace(model.law, preload=0, samples=max(256, 2 * h + 1))
        data = [frame.direct(j * self.omega) for j in range(h + 1)]
        self.G = np.array([a[:-1, :-1] for a in data])
        self.free = np.zeros((h + 1, len(self.ports)), complex)
        self.free[0, ::3] = OVERLAP
        self.free[2] = data[2][:-1, -1]

    def balance(self, k):
        return JenkinsBalance(self.G, self.free, self.area, replace(self.law, kn=k))

    def linearize(self, z):
        if not np.isfinite(z[-1]) or abs(z[-1]) > 40:
            raise ArithmeticError("Trial stiffness left the search range")
        k = np.exp(z[-1])
        eq = self.balance(k)
        lin = eq.linearize(z[:-1].reshape(eq.shape))
        return lin.residual.ravel(), lin.jacobian, k * lin.partials["kn"].ravel()

    def project(self, shoot, z):
        a = shoot.project(shoot.halves(z, keep=True)[-2:], self.ports, self.h)
        a[0, ::3] += OVERLAP
        return a.reshape(self.h + 1, -1, 3)

    def start(self, shoot, flip):
        """Only the T-orbit and its critical mode are used, never a solved 2T orbit."""
        z, _ = shoot.predictor(flip, 0.001)
        trial = self.project(shoot, z)
        v = np.zeros_like(trial)
        v[1::2] = trial[1::2]
        size = np.linalg.norm(v)
        if not size > 1e-10:
            raise ArithmeticError("Critical mode is not observable at the ports")
        v /= size
        trial[1::2] = 0.03 * v[1::2]

        def pack(a):
            return pairs(a.reshape(self.h + 1, -1)).ravel()

        return correct_section(self.linearize, np.r_[pack(trial), z[-1]], np.r_[pack(v), 0.0])

    def lift(self, orbit):
        """Recover a,b from the harmonic net loads, including dx/dθ = i h x/2."""
        force = self.frame.ports[-1].toarray().ravel()
        x = []
        for j, f in enumerate(orbit.reaction):
            rhs = (j == 2) * force - self.ports.T @ f.ravel()
            dynamic = self.frame.dynamic(j * self.omega).toarray()
            u = 1e6 * np.linalg.solve(dynamic, rhs)
            jump = self.ports @ u
            if j == 0:
                jump[::3] += OVERLAP
            if not np.max(abs(jump - orbit.displacement[j].ravel())) < 1e-7:
                raise ArithmeticError("Inconsistent harmonic field recovery")
            x.append(np.r_[u, 0.5j * j * u])
        x = np.asarray(x).real
        return np.r_[x.sum(axis=0), (-1.0) ** np.arange(len(x)) @ x]

    def measure(self, p, *, shoot=None):
        k = np.exp(p.state[-1])
        q = p.state[:-1].reshape(len(self.area), 3, 2 * self.h + 1)
        coeff = phasors(q)
        odd = np.linalg.norm(coeff[1::2])
        if odd < 1e-6:
            raise ArithmeticError("Vanishing odd harmonics, returned to the T branch")
        defect = None
        if shoot is not None:
            state = self.lift(self.balance(k).orbit(q))
            defect = np.max(abs(shoot.linearize(np.r_[state, p.state[-1]])[0]))
        return dict(
            kn=k,
            half_um=abs(coeff[1, 0, 0]),
            drive_um=abs(coeff[2, 0, 0]),
            residual_um=p.residual,
            odd_um=odd,
            defect_um=defect,
        )


def study(orders=(14, 30, 62), *, step=0.05, panels=64):
    """Compare A and B independently. Keep failed HB attempts in the event table."""
    if (
        not 0 < step < 1
        or any(type(h) is not int or h < 2 for h in orders)
        or len(set(orders)) != len(orders)
    ):
        raise ValueError("Need a step in (0,1) and distinct harmonic orders >= 2")
    shot = Shooting(panels, extrema=True)
    single = list(shot.trace())
    flips = [p for label, p in shot.flips(single)]
    if len(flips) != 3:
        raise ArithmeticError("Expected three simple multiplier crossings, refine the T branch")
    shoot = TwoPeriod(shot)
    end = shoot.start(flips[1], 0.05)
    paths, events = [], []
    for branch, flip, stop, targets in (
        ("A", flips[0], np.exp(end.state[-1]), [10.8, 20, 29.6]),
        ("B", flips[2], STOP, [55, 152, 192]),
    ):
        path = shoot.follow(shoot.start(flip), stop, step)
        if branch == "A":
            print("Cross-check at the return end (µm)", shoot.match(path, end), flush=True)
        rows = [dict(branch=branch, method="shooting", **shoot.measure(p)) for p in path]
        paths.extend(rows)
        for stream in (stiffness_events(shoot.linearize, path, targets), shoot.flips(path, rows)):
            for label, p in stream:
                events.append(
                    dict(
                        branch=branch,
                        method="shooting",
                        event=label,
                        **shoot.measure(p, check=True),
                        failure="",
                    )
                )
        for h in orders:
            hb = HalfFrequency(h)
            name = f"H{h}"
            try:
                hb_stop = targets[-1] if branch == "A" else STOP
                path = list(
                    trace_sections(
                        hb.linearize,
                        hb.start(shoot, flip),
                        lambda p: p.state[-1] >= np.log(hb_stop),
                        step=step,
                        retry_errors=(ArithmeticError, TangentError),
                    )
                )
                rows = [dict(branch=branch, method=name, **hb.measure(p)) for p in path]
                hits = [
                    dict(branch=branch, method=name, event=tag, **hb.measure(p, shoot=shoot))
                    for tag, p in stiffness_events(hb.linearize, path, targets)
                ]
            except (ArithmeticError, TangentError) as exc:
                events.append(dict(branch=branch, method=name, event="failed", failure=str(exc)))
                print(branch, name, exc, flush=True)
                continue
            paths.extend(rows)
            events.extend(hits)
            print(branch, name, len(path), "steps", flush=True)
    return paths, events


def main():
    from papers.output import plot, save, table

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=int, nargs="*", default=[14, 30, 62])
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--panels", type=int, default=64)
    args = parser.parse_args()
    paths, events = study(**vars(args))
    table(PAPER, "period_doubling_path", paths)
    table(PAPER, "period_doubling", events)
    fig, axes = plot()
    for branch, ax in zip(("A", "B"), axes):
        for method in dict.fromkeys(r["method"] for r in paths):
            path = [r for r in paths if r["branch"] == branch and r["method"] == method]
            if path:
                style = dict(color="black", ls="--", zorder=3) if method == "shooting" else {}
                ax.plot(
                    [r["kn"] for r in path], [r["half_um"] for r in path], label=method, **style
                )
        for tag, marker in (("fold", "o"), ("flip", "^")):
            hits = [
                r
                for r in events
                if r["method"] == "shooting" and r["branch"] == branch and r["event"] == tag
            ]
            ax.scatter(
                [r["kn"] for r in hits],
                [r["half_um"] for r in hits],
                label=tag,
                marker=marker,
                zorder=4,
            )
        ax.set(
            title=f"2T branch {branch}",
            xlabel="Normal stiffness (N/µm)",
            ylabel="53 Hz amplitude (µm)",
        )
        ax.legend(ncols=3, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(PAPER, "period_doubling", fig)


if __name__ == "__main__":
    main()
