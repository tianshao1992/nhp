"""以频率为延拓变量 / Trace forced responses and closed loops."""

from dataclasses import dataclass
from math import isfinite

import torch

from ..local import NewtonSolver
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

    def steps(self, problem, *, initial=None):
        """Yield (ω, X, info), with ω in rad/s and the AFT cache at this point.

        initial 只指定起点 Fourier 系数。探测始终从校正后的起点解出发。
        默认只用探测点估计步长。With secant=True both seeds belong to the curve
        and the previous accepted point orients each step. endpoints=True retains
        the starting point and solves at the exact stopping frequency after a crossing.
        Both seeds and the endpoint inherit max_err unless overridden in newton_options.
        After failure at the endpoint, retry once from the local chord, with the same tolerance.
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
            # A fresh linear seed can select another root at the probe even
            # when the first point lies on a smooth continuation branch.
            x1 = newton.solve_w_X(w1, X0=x)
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
                target = newton.balance.scalar(stop)
                x, info = _endpoint(newton, target, target, old, (w, x))
                yield target, x, info
                return
            yield w, x, arc.last_info
            if crossing >= 0 or (self.lower_limit is not None and w.item() <= self.lower_limit):
                return
        raise SweepLimit("达到延拓点数上限")
