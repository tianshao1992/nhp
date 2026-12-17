"""Petrov 稳定性系列的单自由度算例 / SDOF models shared by the four papers."""

from math import tau

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig, expm
from scipy.optimize import root

from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver
from nhp.forces import Cubic, Friction
from nhp.stability import StabilitySolver

# 式中阻尼与图示阻尼分列 / Compare the printed damping with the one inferred from Fig. 2.
PRINTED = 0.1 / np.sqrt(40)
FIGURE = 0.1 * np.sqrt(40)


def oscillator(fn, damping=FIGURE, harmonics=10, *, K=40, force=100):
    return HarmonicBalance(
        Model(K=K, C=damping, M=1),
        HarmonicLoad((0,), sine=force),
        fn,
        HBConfig(harmonics=harmonics, samples=256, derivatives="analytic"),
    )


def solve(problem, omega, seed=None):
    return NewtonSolver(problem, max_iter=36, max_err=1e-11).solve_w_X(omega, X0=seed)


def wave(q, phase, order=0):
    """任意相位重构 x 或相位导数 / Evaluate real Fourier coefficients."""
    pairs = np.asarray(q).reshape(-1, 2)
    h = np.arange(len(pairs))
    modes = (pairs[:, 0] - 1j * pairs[:, 1]) * (1j * h) ** order
    modes[0] = modes[0].real
    return np.real(np.exp(1j * np.asarray(phase)[..., None] * h) @ modes)


def amplitude(q):
    """局部二次插值细化全波形绝对峰值 / Refine an FFT peak."""
    coeff = np.asarray(q).reshape(-1, 2)
    modes = (coeff[:, 0] - 1j * coeff[:, 1]) / 2
    modes[0] = coeff[0, 0]
    history = np.abs(np.fft.irfft(modes, n=2048, norm="forward"))
    i = history.argmax()
    left, peak, right = history[[(i - 1) % len(history), i, (i + 1) % len(history)]]
    if 2 * peak == left + right:
        return peak
    return peak + (left - right) ** 2 / (8 * (2 * peak - left - right))


def curve(problem, start=26, stop=2, step=0.025):
    """按弧长保留折返 / Keep the continuation order through folds."""
    sweep = FrequencySweep(
        start=start,
        stop=stop,
        arc_len=step,
        weight=1 / 20,
        weight_w=1 / 10,
        max_iter=22,
        max_step=25,
        min_step=1e-10,
        endpoints=True,
    )
    result = sweep.solve(problem)
    if result.failure or result.values[-1] != stop:
        raise RuntimeError(f"Did not reach {stop}: {result.failure}")
    return result


def real_parts(problem, w, q):
    values, _ = StabilitySolver(problem).solve(w, q)
    return np.sort(values[:, 0])


def duffing_branches(damping=FIGURE, k=10, omega=17):
    """单谐波幅值三次方程只给初值 / Refine each fundamental seed with full HB."""
    problem = oscillator(Cubic((0,), k), damping)
    beta, detuning, loss = 0.75 * k, 40 - omega**2, damping * omega
    roots = np.roots([beta**2, 2 * beta * detuning, detuning**2 + loss**2, -(100**2)])
    solutions = []
    for r in np.sort(roots):
        if not np.isreal(r) or r.real <= 0:
            continue
        a = -100j / (detuning + beta * r + 1j * loss)
        q = np.zeros(problem.size)
        q[2:4] = a.real, -a.imag
        solutions.append(solve(problem, omega, q))
    if len(solutions) != 3 or np.any(np.diff(list(map(amplitude, solutions))) < 1e-5):
        raise RuntimeError("Expected three distinct ordered Duffing branches")
    return problem, solutions


def variational(problem, w, q, cycles=1, offset=0.0):
    """立方弹簧的原始运动和变分方程 / Integrate x, v, and Φ̇ = Df Φ simultaneously."""
    k, c, beta, force = (
        problem.model.K.item(),
        problem.model.C.item(),
        problem.fn.k,
        problem.fl.sine,
    )

    def rhs(t, y):
        x, v = y[:2]
        matrix = np.array([[0.0, 1.0], [-k - 3 * beta * x**2, -c]])
        return np.r_[
            v,
            force * np.sin(w * t) - c * v - k * x - beta * x**3,
            (matrix @ y[2:].reshape(2, 2)).ravel(),
        ]

    initial = np.r_[wave(q, 0) + offset, w * wave(q, 0, 1), np.eye(2).ravel()]
    orbit = solve_ivp(
        rhs,
        (0, cycles * tau / w),
        initial,
        method="DOP853",
        atol=1e-11,
        rtol=1e-10,
        t_eval=np.arange(cycles + 1) * (tau / w),
        max_step=tau / w / 64,
    )
    if not orbit.success:
        raise RuntimeError(orbit.message)
    final = orbit.y[:, -1]
    multipliers = np.linalg.eigvals(final[2:].reshape(2, 2))
    return np.max(abs(multipliers)), np.linalg.norm(final[:2] - initial[:2], np.inf), orbit.y[:2]


def checked_root(residual, seed, tol=1e-7):
    """对增广方程直接检查残差 / Require closure even if the solver reports success."""
    state = root(residual, seed, tol=1e-10).x
    error = np.linalg.norm(residual(state), np.inf)
    if not np.isfinite(error) or error > tol:
        raise RuntimeError(f"Matching residual {error:.3g}")
    return state, error


def segment(stiffness, w, phase, t, bias, initial):
    """定刚度区间的精确仿射流 / x''+c x'+k x=100 sin(ωt+φ)+bias."""
    d = FIGURE / 2
    natural = np.sqrt(stiffness - d**2)
    cosine, sine = np.cos(natural * t), np.sin(natural * t) / natural
    transition = np.stack(
        [
            np.stack([cosine + d * sine, sine], axis=-1),
            np.stack([-stiffness * sine, cosine - d * sine], axis=-1),
        ],
        axis=-2,
    )
    transition *= np.exp(-d * t)[..., None, None]
    z = -100j / (stiffness - w**2 + 1j * FIGURE * w)

    def steady(angle):
        value = z * np.exp(1j * angle)
        return np.stack((value.real + bias / stiffness, -w * value.imag), axis=-1)

    return steady(phase + w * t) + transition @ (initial - steady(phase)), transition


def friction_cycle(w, mu, seed, kt=100):
    """镜像粘滑半周期 / Match one stick and one slip, with a force-state reset."""
    limit = 800 * mu
    half = np.pi / w

    def matching(values):
        a, phase, t = values
        y, _ = segment(40 + kt, w, phase, t, kt * a - limit, [a, 0])
        z, _ = segment(40, w, phase + w * t, half - t, limit, y)
        return np.r_[y[0] - a + 2 * limit / kt, z + [a, 0]]

    state, defect = checked_root(matching, seed)
    a, phase, t = state
    if not 0 < t < half or a <= limit / kt:
        raise RuntimeError("Stick-slip pattern changed")
    stuck, _ = segment(40 + kt, w, phase, np.linspace(0, t, 257), kt * a - limit, [a, 0])
    slip, _ = segment(40, w, phase + w * t, np.linspace(0, half - t, 257), limit, stuck[-1])
    if max(stuck[:, 1].max(), slip[:, 1].max()) > 1e-8:
        raise RuntimeError("Extra reversal")
    # 内力为第三个状态，滑移开始时 δT 归零 / Slip saturation resets δT.
    stick = np.array([[0, 1, 0], [-40, -FIGURE, -1], [0, kt, 0]])
    slide = stick.copy()
    slide[2, 1] = 0
    transfer = expm(slide * (half - t)) @ np.diag([1, 1, 0]) @ expm(stick * t)
    values = np.linalg.eigvals(transfer @ transfer)
    mechanical = values[np.argsort(abs(values))[-2:]].astype(complex)
    return state, np.sort_complex(np.log(mechanical) * w / tau), defect


def fold_imag(z, omega):
    """取 Floquet 主值 / Map the imaginary part into the principal strip."""
    return (z + omega / 2) % omega - omega / 2


def friction_model(mu=0.3, kt=100):
    return oscillator(Friction((0,), kx=kt, ky=0, mu=mu, n0=800, a0=0, integration="event"))


def contact_spectrum(p, frequencies):
    """事件 HB 解与粘滑时域指数 / Treat all-stick and periodic sliding separately."""

    phase = np.arange(1024) * tau / 1024
    previous = None
    for w in frequencies:
        q = solve(p, w, previous)
        previous = q
        a = amplitude(q)
        if a < 2.4 + 1e-9:
            # 固定粘着偏置的两根机械模态 / Keep the memory offset fixed.
            d = FIGURE / 2
            beta = abs(fold_imag(np.sqrt(140 - d * d), w))
            yield w, q, None, np.array([-d - 1j * beta, -d + 1j * beta]), 0.0
        else:
            state, la, defect = friction_cycle(
                w, 0.3, [a, phase[np.argmax(wave(q, phase))], 0.8 * np.pi / w]
            )
            yield w, q, state, la, defect


def frequencies():
    return np.unique(np.round(np.r_[np.linspace(5, 30, 101), np.linspace(9.6, 13.8, 85)], 8))


def modes(la, omega):
    """固定两根的列次序 / Sort by real part for a split pair, otherwise by folded frequency."""
    z = la[:, 0] + 1j * fold_imag(la[:, 1], omega)
    index = np.argsort(z.real if np.ptp(z.real) > 1e-6 else z.imag)
    return z[index], index


def projected(p, w, q, order=10, quadratic=True):
    """扰动截断和左右特征向量 / Frozen periodic tangent, smallest |Im λ|.

    Friction here is a paper-style projection only. Compare its two roots
    with the independent return map before interpreting stability.
    """
    slots = np.r_[0, 2 : 2 * (order + 1)]
    take = np.ix_(slots, slots)
    j = p.equilibrium(q, p.scalar(w), True)[1][0]
    a, b, c = [x.detach().numpy()[take] for x in (j, *p.linear.get_B(w))]
    if not quadratic:
        z = eig(-a, b, right=False)
        # The linear approximation has a spurious, large real DC root.
        chosen = z[np.argsort(abs(z))[:2]]
        return modes(np.c_[chosen.real, chosen.imag], w)[0], None
    eye = np.eye(len(a))
    zero = np.zeros_like(a)
    A = np.block([[zero, eye], [a, b]])
    B = np.block([[eye, zero], [zero, -c]])
    z, left, right = eig(A, B, left=True)
    index = np.argsort(abs(z.imag))[:2]
    pair, rank = modes(np.c_[z[index].real, z[index].imag], w)

    def derivative(dj, dc=0):
        # 左右特征向量归一化 / Generalized eigenvalue derivative at fixed mass.
        dA = np.block([[zero, zero], [dj[take], dc * eye]])
        return np.array(
            [
                np.vdot(left[:, i], dA @ right[:, i]) / np.vdot(left[:, i], B @ right[:, i])
                for i in index[rank]
            ]
        )

    return pair, derivative


def describe(z, prefix=""):
    return {
        prefix + name + str(i + 1): value
        for name, values in (("alpha", z.real), ("beta", z.imag))
        for i, value in enumerate(values)
    }


def plot_columns(ax, rows, xname, fields):
    """配对绘图，避免把折返点按频率重排 / Preserve branch order."""
    for field in fields:
        if field == "peak" and "alpha1" in rows[0]:
            for state, color in [(True, "#1850ae"), (False, "#be4031")]:
                selected = [r for r in rows if (max(r["alpha1"], r["alpha2"]) < 0) == state]
                if selected:
                    ax.plot(
                        [r[xname] for r in selected],
                        [r[field] for r in selected],
                        ".",
                        ms=3,
                        color=color,
                        label="Stable" if state else "Unstable",
                    )
            continue
        marker = "o" if field.startswith("fd_") else "."
        ax.plot(
            [r[xname] for r in rows],
            [r[field] for r in rows],
            marker,
            ms=3 if marker == "o" else 2.5,
            fillstyle="none" if marker == "o" else "full",
            label=field,
        )
    ax.set_xlabel("Angular frequency (rad/s)")


def save_figure(fig, path):
    for ax in fig.axes:
        ax.grid(alpha=0.24)
        ax.spines[["right", "top"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
