"""参数延拓和独立工况 / Continuation at fixed frequency and parameter grids."""

from dataclasses import dataclass
from itertools import product
from math import isfinite

import torch

from ..local import NewtonSolver
from .arclength import ArcLengthSolver
from .branch import SweepLimit, _collect, _endpoint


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
        x1 = newton.solve_w_X(w, X0=x)
        ds = torch.sqrt((p1 - p) ** 2 + torch.norm(x1 - x) ** 2)
        direction = 1 if stop > start else -1
        arc = ArcLengthSolver(problem, arc_len=ds, direction=direction)
        for _ in range(self.max_points):
            old = p, x
            p, x = arc.solve_p_X(w, p, x, name)
            if self.endpoints and direction * (p.item() - stop) > 0:
                target = problem.scalar(stop)
                force.setfrom(name, target)
                x, info = _endpoint(newton, w, target, old, (p, x))
                yield target, x, info
                return
            yield p, x, arc.last_info
            if direction * (p.item() - stop) >= 0:
                return
        raise SweepLimit("达到延拓点数上限")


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
