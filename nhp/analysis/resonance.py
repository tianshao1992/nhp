"""共振轨迹延拓与峰值检查 / Trace and verify harmonic resonances."""

from dataclasses import dataclass
from math import floor, isfinite, log10

import torch
from scipy.optimize import brentq

from ..continuation import ArcLengthSolver
from ..local import NewtonSolver, SolveInfo


def _amplitude(coefficients, dof_count, dof, harmonic):
    """谐波幅值 / Harmonic amplitude, Aₕ = √(Xcₕ² + Xsₕ²) at the selected DOF."""
    return coefficients.reshape(-1, 2, dof_count)[harmonic, :, dof].norm().item()


@dataclass(frozen=True)
class PeakPoint:
    """给定谐波幅值的驻点 / A corrected stationary point of the selected amplitude."""

    parameter: float
    frequency: torch.Tensor
    coefficients: torch.Tensor
    info: SolveInfo
    dof_count: int = 1
    dof: int = 0
    harmonic: int = 1

    @property
    def amplitude(self):
        return _amplitude(self.coefficients, self.dof_count, self.dof, self.harmonic)


def solve_peak(solver, name, value, frequency, coefficients=None, *, dof=0, harmonic=1):
    """定参数校正 / At fixed p, solve R(q, ω, p) = 0 and d(Aₕ²/2)/dω = 0."""
    frequency, coefficients = solver.solve_w_p_X(
        frequency,
        value,
        name,
        X0=coefficients,
        DOF=dof,
        harmonic=harmonic,
    )
    return PeakPoint(
        value, frequency, coefficients, solver.last_info, solver.balance.Nf, dof, harmonic
    )


def peak_between(solver, name, value, left, right):
    """插值后校正 / Interpolate then correct, z₀ = (1 − α)z_L + αz_R."""
    if value == right.parameter:
        return right
    fraction = (value - left.parameter) / (right.parameter - left.parameter)
    frequency = torch.lerp(left.frequency, right.frequency, fraction)
    coefficients = torch.lerp(left.coefficients, right.coefficients, fraction)
    return solve_peak(
        solver, name, value, frequency, coefficients, dof=left.dof, harmonic=left.harmonic
    )


def select_peak_cases(points, targets, solver, name):
    """按延拓顺序插入目标参数 / Insert target peaks without reordering the branch.

    Targets map a parameter to a precomputed peak or to None for correction.
    """
    first = points[0]
    remaining = iter(sorted(set(targets) - {first.parameter}))
    target = next(remaining, None)
    locus, cases = [first], [first]
    for left, right in zip(points, points[1:]):
        while target is not None and target <= right.parameter:
            peak = right if target == right.parameter else targets[target]
            if peak is None:
                peak = peak_between(solver, name, target, left, right)
            cases.append(peak)
            if peak is not right:
                locus.append(peak)
            target = next(remaining, None)
        locus.append(right)
    return locus, cases


def iter_peaks(arc, name, start, stop, *, max_steps=5000):
    """从已校正的峰点继续，包含首次越过终点的步。 / Yield steps up to the first crossing."""
    direction = 1 if stop >= start.parameter else -1
    if not isfinite(stop):
        raise ValueError("the final parameter must be finite")
    point = start
    for _ in range(max_steps):
        if direction * (point.parameter - stop) >= 0:
            return
        p, w, q = arc.solve_w_p_X(
            point.frequency,
            point.parameter,
            point.coefficients,
            name,
            DOF=start.dof,
            harmonic=start.harmonic,
        )
        point = PeakPoint(p.item(), w, q, arc.last_info, start.dof_count, start.dof, start.harmonic)
        yield point
    if direction * (point.parameter - stop) < 0:
        raise RuntimeError(f"Continuation step limit reached at {name}={point.parameter:.9g}")


@dataclass(frozen=True)
class PeakTrack:
    """沿一个力参数追踪局部共振峰 / Correct and continue a local amplitude maximum."""

    parameter: str
    start: float
    stop: float
    frequency: float
    arc_len: float = 0.1
    dof: int = 0
    harmonic: int = 1
    weight: float = 1.0
    weight_w: float = 1.0
    weight_p: float = 1.0
    max_iter: int = 24
    max_steps: int = 5000
    max_err: float = 1e-9
    min_step: float | None = None
    max_step: int = 24

    def solve(self, problem, *, coefficients=None):
        name = self.parameter
        case = problem.with_parameters(**{name: self.start})
        newton = NewtonSolver(case, max_iter=self.max_iter, max_err=self.max_err)
        first = solve_peak(
            newton,
            name,
            self.start,
            self.frequency,
            coefficients,
            dof=self.dof,
            harmonic=self.harmonic,
        )
        check_maximum(newton, name, first)
        direction = 1 if self.stop >= self.start else -1
        arc = ArcLengthSolver(
            case,
            self.arc_len,
            direction=direction,
            weight=self.weight,
            weight_w=self.weight_w,
            weight_p=self.weight_p,
            min_step=self.min_step,
            max_iter=self.max_iter,
            max_err=self.max_err,
            max_step=self.max_step,
        )
        points = [first]
        for point in iter_peaks(arc, name, first, self.stop, max_steps=self.max_steps):
            if direction * (point.parameter - self.stop) > 0:
                point = peak_between(newton, name, self.stop, points[-1], point)
            check_maximum(newton, name, point)
            points.append(point)
        return points


def minimum_peak(points, solver, name, *, tolerance=1e-4):
    """细化轨迹上的局部极小值 / Refine a bracketed minimum, or return the best sample."""
    index = min(range(len(points)), key=lambda i: points[i].amplitude)
    best = points[index]
    if index in (0, len(points) - 1):
        return best, False
    lower, upper = points[index - 1].parameter, points[index + 1].parameter
    if not lower < best.parameter < upper:
        return best, False
    selected = solver.balance.harmonic_slice(best.dof, best.harmonic)

    def correct(value):
        return solve_peak(
            solver,
            name,
            value,
            best.frequency,
            best.coefficients,
            dof=best.dof,
            harmonic=best.harmonic,
        )

    def slope(value):
        point = correct(value)
        # 驻点 A_ω = 0。 / Along a peak, dA/dp = A_p = (Pq)ᵀ(Pq_p) / A.
        q = point.coefficients
        q_p = solver.solve2(point.frequency, value, q, None, name)
        return (q[:, selected] * q_p[:, selected]).sum().item() / point.amplitude

    if not slope(lower) < 0 < slope(upper):
        return best, False
    return correct(brentq(slope, lower, upper, xtol=tolerance)), True


def check_maximum(solver, name, point, *, dw=None):
    """验证固定参数下的局部峰值 / Check negative curvature and optional nearby amplitudes."""
    w, p, q = point.frequency, point.parameter, point.coefficients
    curvature = solver.peak_curvature(w, p, q, name, DOF=point.dof, harmonic=point.harmonic).item()
    if not isfinite(curvature) or curvature >= 0 or point.amplitude <= 0:
        raise RuntimeError(f"The stationary point at {name}={p:.9g} is not a local maximum")
    if dw is not None:
        solver.balance.fn.setfrom(name, p)
        selected = solver.balance.harmonic_slice(point.dof, point.harmonic)
        for offset in (-dw, dw):
            if isinstance(solver, NewtonSolver):
                nearby = solver._fixed(w + offset, q, selected=selected)
            else:
                nearby = solver.solve_w_X(w + offset, X0=q)
            if nearby[:, selected].norm().item() >= point.amplitude:
                raise RuntimeError(f"Local sweep failed to confirm the maximum at {name}={p:.9g}")
    # 驻点处 (A²/2)″ = A A″。 / Return the curvature of amplitude itself.
    return curvature / point.amplitude


def decade_peaks(points, solver, name, *, optimum=None, include_end=False):
    """整数量级上的精确峰值 / Correct peaks at powers of ten along a positive branch."""
    start, stop = points[0].parameter, points[-1].parameter
    if not isfinite(stop) or not 0 < start <= stop:
        raise ValueError("decade selection requires positive ordered endpoints")
    exponents = range(floor(log10(start)) + 1, floor(log10(stop)) + 1)
    targets = {10.0**exponent: None for exponent in exponents}
    if include_end:
        targets[points[-1].parameter] = None
    if optimum is not None:
        targets[optimum.parameter] = optimum
    return select_peak_cases(points, targets, solver, name)


@dataclass(frozen=True)
class ResonanceSweep:
    parameter: float
    frequency: tuple[float, ...]
    amplitude: tuple[float, ...]
    peak: tuple[float, float]
    displacement: torch.Tensor
    force: torch.Tensor


@dataclass(frozen=True)
class ResonanceResponse:
    sweeps: tuple[ResonanceSweep, ...]
    locus: tuple[tuple[float, float, float], ...]
    frequency_limits: tuple[float, float]
    harmonic: int = 1


def _branch_from_peak(problem, point, limits, direction):
    arc = ArcLengthSolver(
        problem,
        direction=direction,
        arc_len=0.04,
        weight=1.0 / 40.0,
        weight_w=1.0 / 6.0,
        max_iter=24,
        max_step=36,
        min_step=2e-12,
        max_err=1e-9,
    )
    w, x = point.frequency, point.coefficients
    lower, upper = limits
    points = []
    for _ in range(600):
        w, x = arc.solve_w_X(w, x)
        omega = w.item()
        points.append((omega, _amplitude(x, point.dof_count, point.dof, point.harmonic)))
        if omega <= lower or omega >= upper:
            return points
    raise RuntimeError(
        f"Frequency sweep did not reach {limits} from ω={float(point.frequency):.6g}"
    )


def resonance_response(problem, name, points, cases, frequency_limits=None, *, force_channel=0):
    """从峰向两侧扫频 / Compute both frequency branches and force histories at the peaks.

    默认频限为 [0.5, 1.35 max(ω_peak)] rad/s。 / Pass a pair of limits for a different range.
    """
    if frequency_limits is None:
        frequency_limits = (0.5, 1.35 * max(float(point.frequency) for point in points))
    force = problem.fn
    aft = problem.aft
    previous = force.getfrom(name)
    sweeps = []
    try:
        for point in {point.parameter: point for point in cases}.values():
            force.setfrom(name, point.parameter)
            left = _branch_from_peak(problem, point, frequency_limits, -1)
            right = _branch_from_peak(problem, point, frequency_limits, 1)
            peak = float(point.frequency), point.amplitude
            # 保留弧长顺序，频率允许折返。 / Preserve arclength order across frequency folds.
            branch = [*reversed(left), peak, *right]
            frequency, amplitude = zip(*branch)
            displacement, load = aft.force_history(point.coefficients)
            sweeps.append(
                ResonanceSweep(
                    point.parameter,
                    frequency,
                    amplitude,
                    peak,
                    displacement[force_channel],
                    load[force_channel],
                )
            )
    finally:
        setattr(force, name, previous)
    locus = tuple((point.parameter, float(point.frequency), point.amplitude) for point in points)
    return ResonanceResponse(tuple(sweeps), locus, frequency_limits, points[0].harmonic)
