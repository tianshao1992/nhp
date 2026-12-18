"""间隙和摩擦振子的峰值追踪 / Resonance models, continuation scales and stick limit."""

from math import hypot, isfinite, sqrt, tau

import torch

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.analysis.resonance import iter_peaks, peak_between, solve_peak
from nhp.continuation import ArcLengthSolver
from nhp.forces import Friction, Gap


def gap_problem(derivatives="ad", *, timing_hook=None):
    """单侧间隙峰值问题 / Unilateral stop with event-based projection."""
    model = Model(K=40, C=0.4, M=1)
    fl = HarmonicLoad((0,), sine=100)
    fn = Gap((0,), g=10, k=1, integration="event")
    config = HBConfig(harmonics=3, samples=512, derivatives=derivatives)
    return HarmonicBalance(model, fl, fn, config, timing_hook=timing_hook)


def friction_problem(harmonics, derivatives="ad", *, integration="event", timing_hook=None):
    """恒预载摩擦峰值问题 / Jenkins element under constant normal preload."""
    model = Model(K=40, C=0.4, M=1)
    fl = HarmonicLoad((0,), sine=100)
    fn = Friction((0,), kx=30.0, ky=0.0, n0=0.0, mu=0.3, a0=0.0, integration=integration)
    config = HBConfig(harmonics=harmonics, samples=512, derivatives=derivatives)
    return HarmonicBalance(model, fl, fn, config, timing_hook=timing_hook)


def stiffness_peaks(problem, newton, stop, *, start=1.0, frequency=tau):
    """正刚度峰值延拓 / Continue the peak for positive k and correct the exact endpoint."""
    if not isfinite(stop) or not 0 < start <= stop:
        raise ValueError("require a finite endpoint and 0 < start <= stop")
    first = solve_peak(newton, "k", start, frequency)
    # 各坐标分别缩放 / Scale q, ω and k separately before measuring arclength.
    arc = ArcLengthSolver(
        problem,
        arc_len=0.09,
        max_iter=24,
        max_step=24,
        min_step=1e-9,
        weight=1 / 40,
        weight_w=1 / 6,
        weight_p=1 / max(2000, stop),
    )
    points = [first]
    for point in iter_peaks(arc, "k", first, stop):
        if point.parameter <= 0:
            raise RuntimeError(
                f"The traced peak reached nonpositive stiffness at k={point.parameter:.9g}"
            )
        if point.parameter >= stop:
            point = peak_between(newton, "k", stop, points[-1], point)
        points.append(point)
    return points


def preload_peaks(problem, newton, stop, *, seeds=(10.0, 20.0)):
    """恒预载单自由度 Jenkins 振子 / Peaks of a constant-load Jenkins oscillator.

    假定外载为恒幅单谐波。 / The all-stick formula assumes constant-amplitude harmonic forcing.
    """
    model, force = problem.model, problem.fn
    if model.Nf != 1 or force.a0 != 0 or force.mu <= 0:
        raise ValueError("require one tangential DOF, constant normal load and positive friction")
    if not isfinite(stop) or not 0 < seeds[0] < seeds[1] <= stop:
        raise ValueError("require two increasing positive seeds and a finite endpoint")
    mass, damping, stiffness = model.M.item(), model.C.item(), model.K.item()
    first = solve_peak(newton, "n0", seeds[0], sqrt(stiffness / mass))
    second = solve_peak(newton, "n0", seeds[1], first.frequency, first.coefficients)

    # 两点确定初始弧长 / The first chord gives ds in (q/40, ω/6.3, N₀/500).
    scales = first.coefficients.new_tensor([40.0] * first.coefficients.numel() + [6.3, 500.0])
    chord = torch.cat(
        (
            (second.coefficients - first.coefficients).flatten(),
            second.frequency - first.frequency,
            first.frequency.new_tensor([second.parameter - first.parameter]),
        )
    )
    arc = ArcLengthSolver(
        problem,
        arc_len=(chord / scales).norm(),
        weight=1 / scales,
        min_step=1e-9,
        max_step=16,
        max_iter=18,
        max_err=1e-9,
    )

    # 全粘着分支等效为线性弹簧 / In centered stick, K_eff = K + kx and μN₀ > kx A₁.
    k_stick = stiffness + force.kx
    w_stick = sqrt(k_stick / mass - damping**2 / (2 * mass**2))
    excitation = newton.balance.forcing(first.frequency)[0, 2:4].norm().item()
    a_stick = excitation / hypot(k_stick - mass * w_stick**2, damping * w_stick)
    p_stick = force.kx * a_stick / force.mu

    def all_stick(point):
        return (
            point.parameter > p_stick
            and abs(point.frequency.item() - w_stick) < 1e-7
            and abs(point.amplitude - a_stick) < 1e-7
            and point.coefficients[0, 4:].norm().item() < 1e-7
        )

    points = [first, second]
    for point in iter_peaks(arc, "n0", second, stop):
        if point.parameter > stop:
            point = solve_peak(newton, "n0", stop, point.frequency, point.coefficients)
        points.append(point)
        # 已确认全粘着时峰值与预载无关。 / Beyond stick the peak stays constant.
        if point.parameter < stop and all_stick(point):
            points.append(solve_peak(newton, "n0", stop, point.frequency, point.coefficients))
            break
    return points
