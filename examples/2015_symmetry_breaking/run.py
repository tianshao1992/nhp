"""Petrov GT2015-43670 · Eq. (39), Figs. 4–8. Run from the repository root."""

from math import tau
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

from examples.stability_support import amplitude, oscillator, save_figure, solve, variational
from nhp import ArcLengthSolver, FrequencySweep
from nhp.forces import Cubic
from nhp.tools.Results import write_csv

OUT = Path(__file__).parent / "results"


def build():
    return oscillator(Cubic((0,), 10000), 1, 19, K=-1000, force=2000)


def tangent(p, w, q):
    """直流和偶次子空间 / Remove the dummy DC sine column."""
    even = np.flatnonzero(np.arange(p.size) // 2 % 2 == 0)
    even = np.delete(even, 1)
    j = p.equilibrium(p.coefficients(q), p.scalar(w), True)[1][0].numpy()
    return j[np.ix_(even, even)], even


def even_mode(p, w, q):
    block, _ = tangent(p, w, q)
    return np.linalg.slogdet(block)[0] * np.linalg.svd(block, compute_uv=False)[-1]


def crossing(p, w0, q0, w1, q1):
    """跟踪主支，不在求根途中换支 / Interpolate only within this branch segment."""
    odd = np.flatnonzero(np.arange(p.size) // 2 % 2 == 1)
    z0 = np.r_[q0.ravel()[odd], w0 / (10 * tau)]
    z1 = np.r_[q1.ravel()[odd], w1 / (10 * tau)]
    direction = (z1 - z0) / np.linalg.norm(z1 - z0)

    def state(z):
        q = np.zeros(p.size)
        q[odd] = z[:-1]
        return z[-1] * 10 * tau, p.coefficients(q)

    def solution(a):
        seed = z0 + a * (z1 - z0)

        def residual(z):
            w, q = state(z)
            r, j = p.equilibrium(q, p.scalar(w), True, frequency=True)
            jac = j.numpy()[0, odd, :] / 2000
            return np.r_[r.numpy()[0, odd] / 2000, direction @ (z - seed)], np.vstack(
                [np.c_[jac[:, odd], jac[:, -1] * 10 * tau], direction]
            )

        z = root(residual, seed, jac=True, tol=1e-11).x
        if np.max(abs(residual(z)[0])) > 1e-9:
            raise RuntimeError("Symmetric branch correction failed")
        return state(z)

    return solution(brentq(lambda a: even_mode(p, *solution(a)), 0, 1, xtol=1e-12))


def symmetry_split(p, w0, q0):
    """以零模态投影作新坐标，避开奇异点 / Fix a nonzero even-mode projection."""
    block, even = tangent(p, w0, q0)
    v = np.zeros(p.size)
    v[even] = np.linalg.svd(block)[2][-1]
    if v[0] < 0:
        v = -v
    ds = 0.002

    def system(z):
        q, w = p.coefficients(z[:-1]), p.scalar(z[-1])
        r, j = p.equilibrium(q, w, True, frequency=True)
        return np.r_[r.numpy().ravel() / 2000, v @ z[:-1] - ds], np.vstack(
            [j.numpy()[0] / 2000, np.r_[v, 0]]
        )

    z = root(system, np.r_[q0.numpy().ravel() + ds * v, w0], jac=True, tol=1e-10).x
    if np.linalg.norm(system(z)[0], np.inf) > 1e-9:
        raise RuntimeError("Could not switch branches")
    return z[-1], p.coefficients(z[:-1])


def secondary(p, start):
    w, q = symmetry_split(p, *start)
    previous = start
    points = [start, (w, q)]
    arc = ArcLengthSolver(
        p, arc_len=0.004, weight=0.5, weight_w=1 / (20 * tau), max_iter=20, max_step=22
    )
    for _ in range(500):
        wn, qn = arc.solve_w_X(w, q, previous=previous)
        # 对偶次系数的整体方向做检测，单个直流分量可能碰巧过零。
        if (
            np.dot(q.numpy().reshape(-1, 2)[::2].ravel(), qn.numpy().reshape(-1, 2)[::2].ravel())
            < 0
        ):
            break
        previous = (w, q)
        w, q = wn.item(), qn
        if not tau <= w <= 30 * tau:
            break
        points.append((w, q))
    else:
        raise RuntimeError("Unclosed secondary branch")
    return points


def transient(start, stop):
    """线性扫频，按每 0.1 秒的实际时间窗口提取极值 / Chirp envelope."""
    rate = np.sign(stop - start) * 0.03
    duration = (stop - start) / rate

    # 两个方向均从正势阱静平衡出发。
    def rhs(t, z):
        x, v = z
        return [
            v,
            2000 * np.sin(tau * (start * t + rate * t * t / 2)) - v + 1000 * x - 10000 * x**3,
        ]

    t = np.linspace(0, duration, round(duration * 10) * 100, endpoint=False)
    result = solve_ivp(
        rhs,
        (0, duration),
        [np.sqrt(0.1), 0],
        method="DOP853",
        t_eval=t,
        rtol=2e-7,
        atol=2e-9,
        max_step=0.005,
    )
    if not result.success:
        raise RuntimeError(result.message)
    x = result.y[0].reshape(-1, 100)
    return start + rate * t.reshape(-1, 100).mean(axis=1), x.min(axis=1), x.max(axis=1)


def main():
    p = build()
    result = FrequencySweep(
        start=30 * tau,
        stop=tau,
        arc_len=0.008,
        weight=0.5,
        weight_w=1 / (20 * tau),
        max_iter=25,
        max_step=20,
        min_step=1e-9,
        endpoints=True,
    ).solve(p)
    if result.failure:
        raise RuntimeError(result.failure)
    major = list(zip(result.values, result.coefficients))
    signs = [np.linalg.slogdet(tangent(p, w, q)[0])[0] for w, q in major]
    events = [crossing(p, *major[i], *major[i + 1]) for i in np.flatnonzero(np.diff(signs))]
    print("Bifurcations [Hz]", [round(w / tau, 6) for w, _ in events], flush=True)
    write_csv(
        OUT / "bifurcations.csv",
        [
            dict(frequency_Hz=w / tau, peak=amplitude(q), even_singular=abs(even_mode(p, w, q)))
            for w, q in events
        ],
    )

    # 同一条闭环只跟踪一次 / Track each loop once, then reflect it by -x(θ+π).
    unused = set(range(len(events)))
    secondary_curves = []
    while unused:
        i = min(unused)
        unused.remove(i)
        points = secondary(p, events[i])
        if unused and points[-1][0] < 29.8 * tau:
            w, q = points[-1]

            def distance(j):
                return np.linalg.norm(q.numpy() - events[j][1].numpy()) + abs(w - events[j][0]) / (
                    10 * tau
                )

            j = min(unused, key=distance)
            if distance(j) < 0.04:
                points.append(events[j])
                unused.remove(j)
        secondary_curves.append(points)
        print(i, len(points), points[-1][0] / tau, flush=True)
    first = events[0][0] / tau
    checks = []
    for f, sign in [(13.5, 0), (first, 0), (first + 0.1, 0), (first + 0.1, 1), (first + 0.1, -1)]:
        q = solve(p, tau * f)
        if sign:
            q[0, 0] += 0.15 * sign
            q = solve(p, tau * f, q)
        rho, closure, _ = variational(p, tau * f, q)
        checks.append(
            dict(hz=f, sign=sign, dc=q[0, 0].item(), peak=amplitude(q), rho=rho, closure=closure)
        )
    write_csv(OUT / "stability.csv", checks)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    rows = []
    for i, data in enumerate([major, *secondary_curves]):
        f = np.array([w / tau for w, q in data])
        x = np.array([np.asarray(q).ravel() for w, q in data])
        h = (x[:, ::2] - 1j * x[:, 1::2]) / 2
        h[:, 0] = x[:, 0]
        y = np.fft.irfft(h, n=2048, axis=1, norm="forward")
        lo, hi = y.min(axis=1), y.max(axis=1)
        for sign in [1] if i == 0 else [1, -1]:
            a, b = (lo, hi) if sign == 1 else (-hi, -lo)
            rows.extend(
                dict(branch=i, mirror=sign, hz=u, minimum=bottom, maximum=top, dc=sign * m)
                for u, bottom, top, m in zip(f, a, b, x[:, 0])
            )
            for ax in axes.ravel():
                for v in (a, b):
                    ax.plot(
                        f,
                        v,
                        color="#bf413b" if not i else ("#188467" if sign == 1 else "#285eac"),
                        lw=0.95,
                    )
    write_csv(OUT / "branches.csv", rows)
    axes[0, 0].scatter(
        [w / tau for w, q in events],
        [amplitude(q) for _, q in events],
        facecolors="none",
        edgecolors="k",
        s=18,
        zorder=4,
    )
    axes[0, 0].set(
        title="Figs. 4–5   Main and asymmetric branches", xlim=(1, 30), ylim=(-2.05, 2.05)
    )
    axes[0, 1].set(title="Fig. 6   Superharmonic branches", xlim=(1, 8), ylim=(0.7, 1.12))
    transients = []
    for ax, start, stop, fig_no in [(axes[1, 0], 1, 26, 7), (axes[1, 1], 30, 1, 8)]:
        f, a, b = transient(start, stop)
        transients.extend(
            dict(start=start, hz=u, minimum=bottom, maximum=top) for u, bottom, top in zip(f, a, b)
        )
        ax.fill_between(f, a, b, color="#212326", alpha=0.25, label="Time sweep")
        ax.set(title=f"Fig. {fig_no}   {start} → {stop} Hz", xlim=(1, 30), ylim=(-2, 2))
    for ax in axes.ravel():
        ax.set(xlabel="Excitation frequency (Hz)", ylabel="Displacement")
    save_figure(fig, OUT / "fig04_08.png")
    write_csv(OUT / "time_sweeps.csv", transients)


if __name__ == "__main__":
    main()
