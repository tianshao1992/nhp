"""在已接受点提取频响与时程 / Record accepted states in continuation order."""

from dataclasses import dataclass, replace
from itertools import product
from math import isfinite
from warnings import warn

import numpy as np
import torch
from scipy.optimize import root

from .solver import ArcLengthSolver, NewtonSolver, SolverError


@dataclass
class Sweep:
    """Each row is one accepted point. Columns of amplitude follow force.DOF."""

    values: np.ndarray
    amplitude: np.ndarray
    iterations: np.ndarray
    coefficients: np.ndarray
    displacement: np.ndarray
    force: np.ndarray
    history: np.ndarray | None = None
    failure: str | None = None
    coordinate: str = "w"
    frequency: float | None = None
    dof_count: int = 1

    def harmonic_amplitude(self, dof=0, harmonic=1):
        """全局自由度的谐波幅值 / √(aₕ²+bₕ²), independent of time sampling."""
        q = self.coefficients.reshape(len(self.values), -1, 2, self.dof_count)
        if not 0 <= dof < self.dof_count or not 1 <= harmonic < q.shape[1]:
            raise ValueError("select a global DOF and a retained positive harmonic")
        return np.linalg.norm(q[:, harmonic, :, dof], axis=1)

    def crossings(self, problem, w, *, rtol=1e-7, max_err=1e-11):
        """定频截面的不同交点 / Re-solve transverse crossings in continuation order.

        Use the full Fourier vector to distinguish responses with equal amplitude.
        Tangencies or crossings skipped between two saved points need finer tracing.
        """
        if self.coordinate != "w" or not isfinite(w) or w <= 0 or not 0 < rtol < 1:
            raise ValueError("require a frequency sweep, positive frequency and tolerance")
        solver = NewtonSolver(problem, max_iter=25, max_err=max_err)
        delta = self.values - float(w)
        roots = []
        for i in range(len(delta)):
            if delta[i] == 0:
                seed = self.coefficients[i]
            elif i and delta[i - 1] * delta[i] < 0:
                fraction = delta[i - 1] / (delta[i - 1] - delta[i])
                left, right = self.coefficients[i - 1 : i + 1]
                seed = left + fraction * (right - left)
            else:
                continue
            q = solver.solve_w_X(w, X0=seed)
            if not any(_same_state(q, other, rtol) for other in roots):
                roots.append(q)
        return roots


def _same_state(q, other, rtol):
    scale = max(torch.linalg.vector_norm(q), torch.linalg.vector_norm(other))
    return bool(torch.linalg.vector_norm(q - other) <= rtol * scale)


def correct_fold(problem, w, q):
    """校正光滑的简单折点 / Solve R = 0, Jv = 0, vᵀv = 1 near a frequency reversal."""
    n = problem.size
    q = problem.coefficients(q)
    omega = problem.scalar(w)
    _, j = problem.equilibrium(q, omega, True)
    # 排除直流正弦占位 / The dummy block can dominate the smallest singular value.
    active = np.r_[: problem.Nf, 2 * problem.Nf : n]
    v = np.zeros(n)
    v[active] = np.linalg.svd(j.cpu().numpy()[0][np.ix_(active, active)])[2][-1]
    # Use force units for R and Jv, including micrometre-scale oscillations.
    scale = max(1.0, problem.forcing(omega).abs().max().item())
    length = torch.linalg.vector_norm(q).item()
    if length == 0:
        raise ValueError("a fold needs a nonzero response seed")

    def equations(z):
        omega = problem.scalar(z[n])
        v = z[n + 1 :]
        r, tangent = problem.equilibrium(problem.coefficients(z[:n]), omega, True, frequency=True)
        tangent = tangent.cpu().numpy()[0]
        j = tangent[:, :n]
        residual = np.r_[r.cpu().numpy()[0] / scale, (length / scale) * (j @ v), v @ v - 1]
        # D_q(Jv) 只需 Hessian 的方向导数 / Contract the Hessian with v.
        jac = np.zeros((2 * n + 1, 2 * n + 1))
        jac[:n, : n + 1] = tangent / scale
        h = problem.aft.get_jacobian(vec2=problem.coefficients(v))
        jac[n:-1, :n] = h.detach().cpu().numpy()[0]
        jac[n:-1, n] = problem.linear.get_DADw(omega).cpu().numpy()[0] @ v
        jac[n:-1, n + 1 :] = j
        jac[n:-1] *= length / scale
        jac[-1, n + 1 :] = 2 * v
        return residual, jac

    result = root(equations, np.r_[q.cpu().numpy()[0], omega.item(), v], jac=True, tol=1e-11)
    if not result.success or not result.x[n] > 0 or not np.linalg.norm(result.fun, np.inf) <= 1e-8:
        raise RuntimeError(f"fold correction failed at {w}: {result.message}")
    return result.x[n], result.x[:n]


@dataclass(frozen=True)
class FrequencySweep:
    """扫频配置 / Pseudo-arclength continuation in (q, ω), with ω in rad/s."""

    start: float
    stop: float = 0.5
    probe: float | None = None
    arc_len: float | None = None
    endpoints: bool = False
    secant: bool = False
    weight: float = 1.0
    weight_w: float = 1.0
    max_points: int = 5000
    max_iter: int = 10
    max_step: int = 10
    max_err: float = 1e-10
    min_step: float | None = None
    lower_limit: float | None = None
    keep_history: bool = False
    newton_options: dict | None = None

    def solve(self, problem, *, initial=None):
        return _collect(
            problem.aft, self.steps(problem, initial=initial), keep_history=self.keep_history
        )

    def solve_loop(self, problem, *, initial, rtol=1e-7):
        """追踪闭合支 / Require a same-direction return to the initial section.

        start is a regular frequency inside the loop. stop sets the initial
        direction and an outer guard. A partial trace has a nonempty failure.
        """
        if not 0 < rtol < 1:
            raise ValueError("require 0 < rtol < 1")
        options = {"max_iter": 20, "max_err": self.max_err} | (self.newton_options or {})
        sweep = replace(self, endpoints=True, newton_options=options)
        solver = NewtonSolver(problem, **options)
        direction = 1 if self.stop > self.start else -1

        def trace():
            steps = sweep.steps(problem, initial=initial)
            w0, q0, info = next(steps)
            yield w0, q0, info
            previous, delta = q0, 0.0
            departed = False
            for w, q, info in steps:
                current = direction * (w.item() - self.start)
                # 反向经过同频的另一解时继续走。Correct only a forward return.
                if departed and delta < 0 <= current:
                    seed = previous + (q - previous) * (-delta / (current - delta))
                    if torch.norm(seed - q0) <= torch.norm(q - previous):
                        end = solver.solve_w_X(w0, X0=seed)
                        if _same_state(end, q0, rtol):
                            yield w0, end, solver.last_info
                            return
                        problem.equilibrium(q, w, False)  # Restore the accepted AFT state.
                yield w, q, info
                departed |= current > 0
                previous, delta = q, current
            raise SweepLimit("reached frequency guard before closing the loop")

        return _collect(problem.aft, trace(), keep_history=self.keep_history)

    def steps(self, problem, *, initial=None):
        """Yield (ω, X, info), with ω in rad/s and the AFT cache at this point.

        initial 指定起点 Fourier 系数，校正后的解用于探测同一分支。
        默认只用探测点估计步长。With secant=True both seeds belong to the curve
        and the previous accepted point orients each step. endpoints=True retains
        the starting point and solves at the exact stopping frequency after a crossing.
        """
        start, stop, probe = self.start, self.stop, self.probe
        secant, endpoints = self.secant, self.endpoints
        if start == stop or not isfinite(stop) or stop <= 0:
            raise ValueError("require a distinct, positive, finite stopping frequency")
        if not isfinite(start) or start <= 0:
            raise ValueError("start must be a positive finite frequency")
        if probe is not None and self.arc_len is not None:
            raise ValueError("provide either a probe frequency or an explicit arc_len")
        if probe is None and self.arc_len is None:
            probe = start + (stop - start) / 100
        if probe == start:
            raise ValueError("provide a probe frequency different from start")
        if secant and (probe is None or not 0 < (probe - start) / (stop - start) <= 1):
            raise ValueError("secant continuation requires a probe between start and stop")
        settings = {"max_iter": 20} | (self.newton_options or {})
        ds = self.arc_len
        newton = NewtonSolver(problem, **settings)
        w = newton.balance.scalar(start)
        x = newton.solve_w_X(w, X0=initial)
        if endpoints or secant:
            yield w, x, newton.last_info
        previous = None
        if probe is not None:
            w1 = newton.balance.scalar(probe)
            x1 = newton.solve_w_X(w1, X0=x if initial is not None else None)
            # 加权弦长 / Initial ds² = ‖Wₓ ΔX‖² + (w_ω Δω)².
            weight = torch.as_tensor(self.weight, dtype=x.dtype, device=x.device)
            dx = weight.reshape(-1)[: x.numel()] * (x1 - x)
            ds = torch.sqrt((self.weight_w * (w1 - w)) ** 2 + torch.norm(dx) ** 2)
            if secant:
                previous, w, x = (w, x), w1, x1
                yield w, x, newton.last_info
                if probe == stop:
                    return

        direction = 1 if stop > start else -1
        arc = ArcLengthSolver(
            problem,
            direction=direction,
            arc_len=ds,
            weight_w=self.weight_w,
            weight=self.weight,
            min_step=self.min_step,
            max_err=self.max_err,
            max_iter=self.max_iter,
            max_step=self.max_step,
        )
        for _ in range(self.max_points):
            old = w, x
            w, x = arc.solve_w_X(w, x, previous=previous)
            if secant:
                previous = old
            crossing = direction * (w.item() - stop)
            if endpoints and crossing > 0:
                w = newton.balance.scalar(stop)
                x = newton.solve_w_X(w, X0=x)
                yield w, x, newton.last_info
                return
            yield w, x, arc.last_info
            if crossing >= 0 or (self.lower_limit is not None and w.item() <= self.lower_limit):
                return
        raise SweepLimit("达到延拓点数上限")


class SweepLimit(RuntimeError):
    """The requested endpoint was not reached within the configured point budget."""


@dataclass(frozen=True)
class ParameterSweep:
    """定频参数延拓 / Follow a connected branch in (q,p) at fixed ω."""

    name: str
    frequency: float
    start: float
    probe: float
    stop: float
    max_points: int = 5000
    endpoints: bool = False

    def solve(self, problem):
        case = problem.with_parameters(**{self.name: self.start})
        return _collect(case.aft, self._steps(case), coordinate=self.name, frequency=self.frequency)

    def _steps(self, problem):
        start, stop, probe = self.start, self.stop, self.probe
        name, frequency = self.name, self.frequency
        if not isfinite(stop) or start == stop or start == probe:
            raise ValueError("provide a distinct finite stop and a probe different from start")
        newton = NewtonSolver(problem, max_iter=20)
        force = problem.fn
        w = newton.balance.scalar(frequency)
        p, p1 = newton.balance.scalar(start), newton.balance.scalar(probe)
        force.setfrom(name, p)
        x = newton.solve_w_X(w)
        if self.endpoints:
            yield p, x, newton.last_info
        force.setfrom(name, p1)
        x1 = newton.solve_w_X(w)
        ds = torch.sqrt((p1 - p) ** 2 + torch.norm(x1 - x) ** 2)
        direction = 1 if stop > start else -1
        arc = ArcLengthSolver(problem, arc_len=ds, direction=direction)
        for _ in range(self.max_points):
            p, x = arc.solve_p_X(w, p, x, name)
            if self.endpoints and direction * (p.item() - stop) > 0:
                p = problem.scalar(stop)
                force.setfrom(name, p)
                x = newton.solve_w_X(w, X0=x)
                yield p, x, newton.last_info
                return
            yield p, x, arc.last_info
            if direction * (p.item() - stop) >= 0:
                return
        raise SweepLimit("达到延拓点数上限")


def _collect(aft, steps, *, coordinate="w", frequency=None, keep_history=False):
    values, amplitudes, iterations, coefficients = [], [], [], []
    history = [] if keep_history else None
    failure = None
    try:
        for value, x, info in steps:
            # 校正后直接读取缓存，避免逐点再投影 / Reuse the accepted projection.
            displacement, force = aft.x_time.detach(), aft.f_time.detach()
            amplitudes.append(displacement.abs().amax(dim=1).cpu().numpy())
            values.append(value.item())
            iterations.append((info.attempts - 1, info.iterations))
            coefficients.append(x.detach().cpu().numpy())
            if keep_history:
                history.append(displacement.cpu().numpy())
    except (SolverError, SweepLimit) as error:
        if not values:
            raise
        failure = str(error)
        warn(f"延拓停止，{failure}", RuntimeWarning, stacklevel=3)

    # 只保留最后一个接受点的滞回环 / Preserve the last accepted loop on failure too.
    return Sweep(
        values=np.asarray(values),
        amplitude=np.asarray(amplitudes),
        iterations=np.asarray(iterations),
        coefficients=np.asarray(coefficients),
        displacement=displacement.cpu().numpy(),
        force=force.cpu().numpy(),
        history=None if history is None else np.asarray(history),
        failure=failure,
        coordinate=coordinate,
        dof_count=aft.Nf,
        frequency=frequency,
    )


class ParameterGrid:
    """独立工况的笛卡尔积 / Cartesian cases, with no continuation between cases."""

    def __init__(self, **axes):
        self.axes = {name: tuple(values) for name, values in axes.items()}
        if not self.axes or not all(self.axes.values()):
            raise ValueError("supply at least one nonempty parameter axis")
        if any(not isfinite(value) for axis in self.axes.values() for value in axis):
            raise ValueError("parameter values must be finite")

    def cases(self, problem):
        for name in self.axes:
            problem.validate_parameter(name)
        for values in product(*self.axes.values()):
            parameters = dict(zip(self.axes, values, strict=True))
            yield parameters, problem.with_parameters(**parameters)

    def solve(self, problem, sweep):
        """按需生成，避免同时保存所有时程 / Stream the results one case at a time."""
        for parameters, case in self.cases(problem):
            yield parameters, sweep.solve(case)
