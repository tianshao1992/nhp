"""粘滑与结构反馈 / EO4 perturbations restricted to the ND0+ND4 H8 subspace."""

import argparse
from dataclasses import dataclass, replace
from math import pi, tau
from unittest.mock import patch

import numpy as np

from nhp.analysis.jenkins_cycle import Cycle, SwitchError
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_reference import _History
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid, rotate
from nhp.harmonic.jenkins import pairs
from papers.disk import ALPHA, BETA
from papers.shroud import sectors, surface

# Original H8 mesh, first full-receptance H7 resonance. Keep this frequency fixed.
HZ = 2805.29305988833
LAW = Law(0.22, 0.10, 3.0, 0.30, 64, "continuous", 1e-11, transfer=True)


@dataclass(frozen=True)
class Modes:
    """Mass-normalized open modes at the contact ports and the applied load."""

    values: np.ndarray
    ports: np.ndarray
    load: np.ndarray
    area: np.ndarray

    def truncate(self, count):
        if not 1 <= count <= self.values.shape[1]:
            raise ValueError("Unavailable modal count")
        return Modes(
            self.values[:, :count], self.ports[..., :count], self.load[:, :count], self.area
        )

    def response(self, hz, harmonics):
        if not 0 < hz < np.inf or type(harmonics) is not int or harmonics < 1:
            raise ValueError("Positive frequency and harmonics required")
        h = np.arange(harmonics + 1)
        w = tau * hz * h[:, None]
        lam = self.values[h % 2]
        return 1e6 / (lam - w**2 + 1j * w * (ALPHA + BETA * lam))

    def balance(self, hz, harmonics, law, grid=PhaseGrid()):
        scale = self.response(hz, harmonics)
        b = self.ports[np.arange(len(scale)) % 2].reshape(len(scale), -1, scale.shape[1])
        g = (b * scale[:, None, :]) @ b.transpose(0, 2, 1)
        free = np.zeros(g.shape[:2], complex)
        free[1] = b[1] @ (scale[1] * self.load[1])
        return JenkinsBalance(g, free, self.area, law, grid=grid)

    def cycle(self, hz, law, phase=0.0):
        """Two parity classes of joints. Each class contributes half the reaction."""
        if not 0 < hz < np.inf:
            raise ValueError("Positive frequency required")
        n = self.values.shape[1]
        w = tau * hz
        scale = 1e6 / w**2
        lam = self.values.ravel()
        even, odd = self.ports
        b = np.vstack([np.concatenate([even, odd], axis=2), np.concatenate([even, -odd], axis=2)])
        f = scale * np.r_[np.zeros(n), self.load[1]]
        return Cycle(
            lam / w**2,
            (ALPHA + BETA * lam) / w,
            b,
            f,
            scale * np.tile(self.area, 2) / 2,
            law,
            phase=phase,
        )

    def seed(self, hz, law, harmonics, phase=0.0):
        """由谐波恢复相位截面 / Recover both mode families and both offset arrays."""
        if law.method != "continuous":
            raise ValueError("Require continuous HB replay")
        sampled = replace(law, method="return", samples=512, transfer=False)
        eq = self.balance(hz, harmonics, sampled, PhaseGrid(2))
        first = eq.newton(fallback=1e-7)
        eq = self.balance(hz, harmonics, law)
        orbit = eq.newton(first.displacement)
        q = pairs(orbit.displacement.reshape(harmonics + 1, -1))
        scale = self.response(hz, harmonics)
        initial = np.zeros((2, 2, self.values.shape[1]))
        for h, force in enumerate(orbit.reaction):
            j = h % 2
            b = self.ports[j].reshape(-1, self.values.shape[1])
            z = scale[h] * ((h == 1) * self.load[j] - b.T @ force.ravel()) * np.exp(1j * h * phase)
            initial[0, j] += z.real
            initial[1, j] -= h * z.imag
        # At the first slip entry T=R u. Offset T−E is constant back to the section.
        offsets = []
        for angle in [phase, phase + pi]:
            for point in rotate(eq.scaled(q), angle):
                path = _History(point, law, law.rtol, law.samples)
                path.slides = []
                path.solve()
                if not path.slides:
                    raise SwitchError("Require slip at every point")
                frame, arc = path.slides[0]
                if arc.t[0] == 0:
                    raise SwitchError("Choose a section strictly inside stick")
                radius, x, y = path.values(arc.t[0])
                offsets.append(radius * frame[:, 0] - [x, y])
        return (
            np.r_[initial.ravel(), np.ravel(offsets)],
            abs(self.area @ orbit.displacement[1, :, 2]) / 2,
            np.max(abs(eq.residual(q))),
        )

    def axial(self, trace):
        # Twice the mean axial motion is the ND4 part of the jump. FFT normalization
        # cancels this factor two when extracting the physical first harmonic.
        n = self.values.shape[1]
        jump = trace[:, n : 2 * n] @ (self.area @ self.ports[1, :, 2])
        return abs(np.fft.rfft(jump)[1]) / len(trace)


def basis(count, divisions=0):
    if type(count) is not int or count < 1:
        raise ValueError("Positive mode count required")
    frames, area, face = sectors(1)
    surf = surface(face, area, divisions)
    values, ports = zip(*(frame.modes(count=count) for frame in frames), strict=True)
    b = [(surf.lift.T @ p[:-1]).reshape(-1, 3, count) for p in ports]
    return Modes(np.array(values), np.array(b), np.array([p[-1] for p in ports]), surf.area)


def contact_metrics(system, trace, hz):
    """Per-sector work in μJ and largest radial first harmonic before area weighting."""
    s = system
    n = s.n
    step = tau / len(trace)
    time = step * np.arange(len(trace))
    x, v, c = np.split(trace.T, [n, 2 * n], axis=0)
    scale = step * (tau * hz) ** 2 / 1e6
    drive = scale * ((s.force @ v) @ np.cos(time + s.phase))
    damping = -scale * np.sum(s.linear[n : 2 * n, n : 2 * n] @ v * v)
    shear = s.elastic @ x + c.reshape(s.m, 2, -1)
    reaction = s.linear[n : 2 * n, 2 * n :] @ shear.reshape(2 * s.m, -1)
    work = -scale * np.sum(reaction * v)
    radial = 2 * np.max(abs(np.fft.rfft(shear[:, 0])[:, 1])) / len(trace)
    return work, drive - damping - work, radial


def solve(model, harmonics=7, *, hz=HZ, law=LAW, phase=0.0):
    """HB seed, local shooting correction and an independent nonlinear replay."""
    s = model.cycle(hz, law, phase)
    seed, ampl, defect = model.seed(hz, law, harmonics, phase)
    first = s.run(seed, tangent=False, rtol=1e-11)
    shot = s.shoot(seed, rtol=1e-11, tol=1e-10)
    replay = s.run(shot.initial, tangent=False, steps=128, rtol=1e-12, samples=4096)
    if replay.error > 1e-8:
        raise SwitchError("Nonlinear replay did not close")
    # Half-period symmetry exchanges the histories on the two classes of joints.
    n = model.values.shape[1]
    x, v, c = np.split(shot.initial, [s.n, 2 * s.n])
    half = np.r_[x[:n], -x[n:], v[:n], -v[n:], np.roll(c, len(c) // 2)]
    symmetry = np.max(abs(half - replay.trace[len(replay.trace) // 2]))
    work, balance, radial = contact_metrics(s, replay.trace, hz)
    if symmetry > 1e-8 or abs(balance) > 1e-5 or work <= 0:
        raise SwitchError("EO4 symmetry or work check failed")
    report = dict(
        hz=hz,
        modes=n,
        points=len(model.area),
        H=harmonics,
        HB_um=ampl,
        HB_residual_um=defect,
        seed_gap=first.error,
        shoot_gap=shot.error,
        replay_gap=replay.error,
        symmetry=symmetry,
        axial_um=model.axial(replay.trace),
        work_uJ=work,
        radial_N=radial,
        balance_uJ=balance,
        events=len(shot.events),
        min_spacing_rad=np.min(np.diff([t for t, _, _ in shot.events])),
        min_normal_N=shot.min_normal,
        friction_drift_N=shot.drift,
        rho=shot.radius,
    )
    return s, shot, report


def newmark(s, initial, steps):
    """Independent constant-average acceleration and endpoint projection."""
    if type(steps) is not int or steps < 8:
        raise ValueError("Use at least eight steps")
    h = tau / steps
    n = s.n
    x, v, c = np.split(initial.copy(), [n, 2 * n])
    jac = s.linear[n : 2 * n]
    k, d, b = np.split(jac, [n, 2 * n], axis=1)
    inverse = np.linalg.solve(np.eye(n) - h * 0.5 * d - h * h * 0.25 * k, np.eye(n))
    forcing = np.cos(h * np.arange(steps + 1) + s.phase)[:, None] * s.force
    a = jac @ initial + forcing[0]
    for f in forcing[1:]:
        pred = x + h * v + h * h * 0.25 * a
        vel = v + h * 0.5 * a
        rhs = k @ pred + d @ vel + f
        candidate = c
        for _ in range(12):
            acc = inverse @ (rhs + b @ candidate)
            x = pred + h * h * 0.25 * acc
            normal = s.law.preload + s.normal @ x
            if np.min(normal) <= 0:
                raise SwitchError("Newmark reached zero pressure")
            radius = s.law.mu * normal
            trial = s.elastic @ x + c.reshape(-1, 2)
            factor = radius / np.maximum(radius, np.linalg.norm(trial, axis=1))
            update = c + ((factor - 1.0)[:, None] * trial).ravel()
            if np.max(abs(update - candidate)) < 1e-13:
                break
            candidate = update
        else:
            raise SwitchError("Newmark iteration did not converge")
        c = update
        a = acc
        v = vel + h * 0.5 * a
    return np.r_[x, v, c]


def audit(system, shot):
    """Ablate only the entry jump. Recompute all events in each perturbed trajectory."""
    s = system
    x = shot.initial
    with patch.object(s, "entry", lambda *args: None):
        wrong = s.run(x, rtol=1e-11)
    refined = s.run(x, steps=128, rtol=1e-12)
    print("rho without entry projection", wrong.radius)
    print("period matrix change after refinement", np.max(abs(refined.period - shot.period)))
    d = np.random.default_rng(19).normal(size=s.size)
    d /= np.linalg.norm(d)
    expected = shot.period @ d
    step = 1e-6

    def error(run):
        diff = (run(x + step * d) - run(x - step * d)) / (2 * step)
        return np.max(abs(diff - expected))

    print(
        "directional difference",
        error(lambda y: s.run(y, tangent=False, steps=128, rtol=1e-12).end),
    )
    for steps in [256, 1024, 4096]:
        gap = np.max(abs(newmark(s, x, steps) - x))
        print(
            "Newmark steps, gap, directional difference",
            steps,
            gap,
            error(lambda y: newmark(s, y, steps)),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", nargs="+", type=int, default=[6], help="Modes per order")
    parser.add_argument("--divisions", type=int, default=0, help="0 nodes, 1 mean, 2 four patches")
    parser.add_argument("--harmonics", nargs="+", type=int, default=[7])
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    full = basis(max(args.count), args.divisions)
    for count in args.count:
        for h in args.harmonics:
            system, shot, report = solve(full.truncate(count), h)
            print(" ".join(f"{k}={v:.12g}" for k, v in report.items()))
            if args.audit:
                audit(system, shot)


if __name__ == "__main__":
    main()
