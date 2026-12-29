"""以频率为延拓变量 / Trace forced responses and closed loops."""

from dataclasses import dataclass, replace
from math import isfinite

import torch

from ..harmonic import is_finite, solve_linear
from ..local import NewtonSolver, SolverError
from .arclength import ArcLengthSolver
from .branch import SweepLimit, _collect, _endpoint
from .isola import loop_steps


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
        steps = loop_steps(self, problem, initial, rtol)
        return _collect(problem.aft, steps, keep_history=self.keep_history)

    def _secant_probe(self, solver, w, x, target, weight):
        """Reach a requested second seed on a locally regular frequency branch."""
        if self.max_step < 1:
            raise ValueError("require a positive attempt limit")
        problem = solver.balance
        origin = w, x
        trial = target
        frequency_weight = problem.scalar(self.weight_w)
        if (
            not is_finite(weight)
            or bool((weight <= 0).any())
            or not 0 < frequency_weight.item() < float("inf")
        ):
            raise ValueError("continuation weights must be positive and finite")
        slope = None
        for attempt in range(1, self.max_step + 1):
            if slope is None:
                try:
                    _, jac = problem.equilibrium(x, w, True, frequency=True)
                    slope = solve_linear(jac[:, :, :-1], -jac[:, :, -1:])
                except torch.linalg.LinAlgError:
                    reason = "singular frequency tangent"
                    break
            dw = trial - w
            delta = dw * slope
            predicted = x + delta
            reason = "non-finite frequency predictor"
            if is_finite(predicted):
                try:
                    q = solver.solve_w_X(trial, X0=predicted)
                except SolverError as error:
                    reason = error.info.message
                else:
                    # A converged but remote root can reverse the initial secant.
                    # Scaling the frequency axis must not make arbitrarily
                    # distant states acceptable. Bound its contribution by
                    # the current state norm times the relative frequency step.
                    size = torch.norm(weight * x)
                    # At zero displacement there is no relative state scale.
                    drift = torch.where(size > 0, size / w, frequency_weight)
                    radius = torch.hypot(
                        torch.norm(weight * delta), torch.minimum(frequency_weight, drift) * dw
                    )
                    correction = torch.norm(weight * (q - predicted))
                    if is_finite(radius) and correction <= radius:
                        if torch.equal(trial, target):
                            info = replace(
                                solver.last_info, attempts=attempt, section="probe-tangent"
                            )
                            return (w, x), q, info
                        # Only the last local secant sets the first arclength step.
                        w, x, slope = trial, q, None
                        # Avoid a final sliver shorter than half the accepted
                        # step. The target still has to pass the same checks.
                        trial = target if (target - w).abs() <= 2.5 * dw.abs() else w + 2 * dw
                        reason = "attempt limit before the requested frequency"
                        continue
                    reason = "correction exceeded the predicted step"
            middle = w + 0.5 * dw
            if torch.equal(middle, w) or torch.equal(middle, trial):
                break
            trial = middle
        w, x = origin
        problem.equilibrium(x, w, False)  # Keep the cache at the last public point.
        raise SolverError(
            replace(
                solver.last_info,
                converged=False,
                attempts=attempt,
                section="probe-tangent",
                message=f"Secant probe failed ({reason}), move the probe closer or use arc_len",
            )
        )

    def steps(self, problem, *, initial=None):
        """Yield (ω, X, info), with ω in rad/s and the AFT cache at this point.

        initial 只指定起点 Fourier 系数。探测始终从校正后的起点解出发。
        默认只用探测点估计步长。With secant=True both seeds belong to the curve
        and the previous accepted point orients each step. Allow max_step attempts
        to reach the probe by local tangent prediction and fixed-frequency correction.
        The frequency weight cannot relax the correction check beyond
        the current nonzero state norm times the relative frequency step.
        Internal subdivisions are not emitted. endpoints=True retains
        the starting point and solves at the exact stopping frequency after a crossing.
        Both seeds and the endpoint inherit max_err unless overridden in newton_options.
        Interpolate the bracketing states first. On failure, retry from the nearer state.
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
        settings = {"max_iter": 20, "max_err": self.max_err} | (self.newton_options or {})
        ds = self.arc_len
        newton = NewtonSolver(problem, **settings)
        w = newton.balance.scalar(start)
        x = newton.solve_w_X(w, X0=initial)
        if endpoints or secant:
            yield w, x, newton.last_info
        previous = None
        if probe is not None:
            w1 = newton.balance.scalar(probe)
            weight = torch.as_tensor(self.weight, dtype=x.dtype, device=x.device)
            weight = weight.reshape(-1)[: x.numel()]
            if secant:
                (w, x), x1, info = self._secant_probe(newton, w, x, w1, weight)
            else:
                # The probe only estimates a step length, never a new solution.
                x1 = newton.solve_w_X(w1, X0=x)
            # 加权弦长 / Initial ds² = ‖Wₓ ΔX‖² + (w_ω Δω)².
            dx = weight * (x1 - x)
            ds = torch.sqrt((self.weight_w * (w1 - w)) ** 2 + torch.norm(dx) ** 2)
            if secant:
                previous, w, x = (w, x), w1, x1
                yield w, x, info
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
                target = newton.balance.scalar(stop)
                x, info = _endpoint(newton, target, target, old, (w, x))
                yield target, x, info
                return
            yield w, x, arc.last_info
            if crossing >= 0 or (self.lower_limit is not None and w.item() <= self.lower_limit):
                return
        raise SweepLimit("达到延拓点数上限")
