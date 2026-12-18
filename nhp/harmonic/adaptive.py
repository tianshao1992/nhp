"""定频逐级增阶 / Check Fourier truncation independently of Newton convergence."""

from copy import copy
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Integral
from typing import TYPE_CHECKING

import torch
from torch.nn.functional import pad

if TYPE_CHECKING:
    from . import HarmonicBalance


@dataclass(frozen=True)
class OrderCheck:
    """相对于较低阶解的系数变化 / Tail contains the newly resolved harmonics."""

    harmonics: int
    iterations: int
    residual: float
    reference: int | None = None
    change: float | None = None
    tail: float | None = None
    tolerance: float | None = None

    @property
    def passed(self):
        # 对称响应可能无偶次项，单独增加一阶不能确认。Check both parities.
        return (
            self.reference is not None
            and self.harmonics - self.reference >= 2
            and self.change <= self.tolerance
        )


@dataclass(frozen=True)
class AdaptiveResult:
    """最后的已校正状态 / Check converged before using it for a sweep."""

    problem: "HarmonicBalance"
    coefficients: torch.Tensor
    history: tuple[OrderCheck, ...]

    @property
    def converged(self):
        return self.history[-1].passed


@dataclass(frozen=True)
class AdaptiveHB:
    """固定相位网格，按给定阶次校正 / Refine at one frequency and fixed sample count.

    For H − h ≥ 2, compare DC, phase and all DOFs, including the band h+1,...,H.
    ‖q_H − pad(q_h)‖₂ ≤ atol + rtol max(‖q_H‖₂, ‖q_h‖₂).
    这是跨阶自洽检查，不保证分支唯一或采样收敛。No bound on untested orders.
    """

    orders: tuple[int, ...] = (1, 3, 5, 7, 9)
    rtol: float = 1e-4
    atol: float = 0.0
    max_iter: int = 20
    max_err: float = 1e-10

    def __post_init__(self):
        orders = tuple(self.orders)
        if (
            len(orders) < 2
            or any(not isinstance(h, Integral) or isinstance(h, bool) or h < 1 for h in orders)
            or any(a >= b for a, b in zip(orders, orders[1:]))
        ):
            raise ValueError("require at least two increasing positive harmonic orders")
        object.__setattr__(self, "orders", orders)
        if not all(isfinite(t) and t >= 0 for t in (self.atol, self.rtol)):
            raise ValueError("require finite nonnegative tolerances")
        if (
            not isinstance(self.max_iter, Integral)
            or isinstance(self.max_iter, bool)
            or self.max_iter < 0
        ):
            raise ValueError("max_iter must be a nonnegative integer")
        if not 0 < self.max_err < float("inf"):
            raise ValueError("max_err must be positive and finite")

    def solve(self, problem, omega, *, initial=None):
        """首阶初值按 orders[0] 给出。Newton failures propagate as SolverError.

        Exhausting the list without a successful comparison returns converged=False.
        """
        from nhp import NewtonSolver

        from .balance import HarmonicBalance

        if problem.config.samples <= 2 * self.orders[-1]:
            raise ValueError("samples must exceed twice the highest requested harmonic order")
        history, recent = [], []
        for h in self.orders:
            config = replace(problem.config, harmonics=h)
            hb = HarmonicBalance(
                problem.model, problem.fl, copy(problem.fn), config, timing_hook=problem.timing_hook
            )
            solver = NewtonSolver(hb, max_iter=self.max_iter, max_err=self.max_err)
            # 只补高阶零值。Do not rescale DC or the existing cosine/sine coefficients.
            seed = initial
            if recent:
                previous = recent[-1]
                seed = pad(previous, (0, hb.size - previous.numel()))
            q = solver.solve_w_X(omega, X0=seed)
            info = solver.last_info
            step = OrderCheck(h, info.iterations, info.scaled_residual)
            if recent:
                j = -2 if len(recent) == 2 and h - history[-1].harmonics == 1 else -1
                ref = recent[j]
                n = ref.numel()
                change = torch.linalg.vector_norm(q - pad(ref, (0, hb.size - n))).item()
                tail = torch.linalg.vector_norm(q[:, n:]).item()
                tol = self.atol + self.rtol * max(q.norm().item(), ref.norm().item())
                step = replace(
                    step, reference=history[j].harmonics, change=change, tail=tail, tolerance=tol
                )
            history.append(step)
            if step.passed:
                break
            recent = [*recent[-1:], q]
        return AdaptiveResult(hb, q, tuple(history))
