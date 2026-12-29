"""Coupled friction contacts. Check each interval before accepting a Fourier order."""

from dataclasses import dataclass, replace
from itertools import groupby
from math import isfinite, pi, tau
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

from ..forces import Friction
from ..local import SolverError
from .contact_cycle import ContactCycle, _inspect

if TYPE_CHECKING:
    from ..fem import ContactResult


@dataclass(frozen=True)
class ContactProbe:
    """A higher-order prediction can veto a stop, but cannot replace an equilibrium."""

    order: int
    reason: str
    initial_error: float | None
    refined_error: float | None
    phase: float | None = None
    duration: float | None = None
    newton_error: float | None = None
    error: str | None = None
    odd_change: float | None = None


@dataclass(frozen=True)
class ContactStep:
    """One corrected order. Angles in radians, changes relative to the preceding order."""

    order: int
    cycle: ContactCycle
    modes: tuple[str, ...]
    coefficients: float | None = None
    dynamic: float | None = None
    phase: float | None = None
    duration: float | None = None
    peak: float | None = None
    loss: float | None = None
    matches: int = 0
    reason: str = "initial"
    starts: tuple[float, ...] = ()  # One transition into each mode, modulo 2π.
    probe: ContactProbe | None = None
    odd_change: float | None = None


@dataclass(frozen=True)
class ContactRefinement:
    """Last equilibrium remains available even when the order budget is exhausted."""

    solution: "ContactResult"
    history: tuple[ContactStep, ...]
    converged: bool
    skipped: tuple[tuple[int, str], ...] = ()


def _rotations(a, b):
    """A different first event is allowed. The direction and mode signs must agree."""
    if len(a) == len(b):
        for i in range(len(b)):
            if a == b[i:] + b[:i]:
                yield i


def _relative(a, b):
    return abs(a - b) / (max(abs(a), abs(b)) or 1.0)


def _align_period(d, old, events):
    """For a 2T basis, a shift by T reverses every odd term and moves every switch."""
    if np.vdot(d[1::2], old[1::2]).real < 0:
        old = old.copy()
        old[1::2] *= -1
        events = tuple((mode, (t + pi) % tau) for mode, t in events)
    return old, events


def _timing(previous, current):
    """Align on the circle without removing physical phase lag relative to forcing."""
    old, a = zip(*previous)
    new, b = zip(*current)
    if len(old) == 1 and old == new:
        return 0.0, 0.0
    a, b = np.asarray(a), np.asarray(b)
    best = (np.inf, np.inf)
    for i in _rotations(old, new):
        other = np.roll(b, -i)
        diff = np.abs((other - a + pi) % tau - pi)
        widths = (np.roll(a, -1) - a) % tau
        sizes = (np.roll(other, -1) - other) % tau
        if min(widths.min(), sizes.min()) <= 0:
            continue
        duration = np.max(abs(widths - sizes) / np.maximum(widths, sizes))
        best = min(best, (float(diff.max()), float(duration)))
    return best


def switch_change(law, previous, current):
    """Compare periodic event sequences of a coupled Jenkins law at the same phase.

    Return maximum phase shift (radians) and relative interval change. Different
    mode sequences give infinite errors. Use identical displacement units.
    """
    before = _inspect(law, previous, matrix_free=True)[1]
    after = _inspect(law, current, matrix_free=True)[1]
    return _timing(before, after)


@dataclass(frozen=True)
class AdaptiveContact:
    """Refine a single two-axis Jenkins port at fixed frequency and load.

    每阶重解。相邻阶都要核对事件顺序、每段时长、切换相位和周期量。
    Absolute tolerances use the units of displacement, phase (rad) or work.
    A match is evidence of consistency only. Both orders can miss the same event.
    Set probe to the number of extra harmonics to check at each provisional stop.
    The probe needs additional frequency blocks, including beyond orders[-1].
    Set probe_through to an absolute harmonic that the probe must include.
    Each provisional stop at H checks max(H + probe, probe_through), if above H.
    For a known band up to ω_max, ceil(ω_max / omega) covers its upper edge
    using the actual Fourier fundamental. A 2T basis uses half the drive frequency.
    绝对上限不代表已求得该阶平衡，也不能保证频带外没有共振。
    With margin_factor > 0, the smaller of two stationary normal margins
    must exceed that factor times their change. This is a grazing diagnostic,
    not an error bound. Set 0 for the original stopping policy.
    max_skips permits a bounded restart after a failed equilibrium correction.
    跳过的阶次没有解支结论。重启后从零开始累计跨阶确认次数。
    For 2T responses set odd_rtol to limit ||Δd|| / ||d_odd|| after a possible
    shift by T. Both odd norms must exceed the displacement floor odd_atol.
    倍周期基底中外力只能有偶次项。奇次过弱时不能用重复单周期解确认停阶。
    """

    orders: tuple[int, ...]
    displacement_rtol: float = 1e-4
    displacement_atol: float = 0.0
    phase_atol: float = 1e-3
    duration_rtol: float = 0.02
    peak_rtol: float = 0.005
    loss_rtol: float = 0.005
    loss_atol: float = 0.0
    confirmations: int = 2
    probe: int = 0
    margin_factor: float = 0.0
    max_skips: int = 0
    odd_rtol: float | None = None
    odd_atol: float = 0.0
    probe_through: int = 0

    def __post_init__(self):
        orders = tuple(self.orders)
        if (
            len(orders) < 2
            or any(isinstance(h, bool) or not isinstance(h, Integral) or h < 1 for h in orders)
            or any(b - a < 2 for a, b in zip(orders, orders[1:]))
        ):
            raise ValueError("Choose positive orders with increments of at least two")
        object.__setattr__(self, "orders", orders)
        if (
            isinstance(self.max_skips, bool)
            or not isinstance(self.max_skips, Integral)
            or self.max_skips < 0
        ):
            raise ValueError("max_skips must be a nonnegative integer")
        if isinstance(self.probe, bool) or not isinstance(self.probe, Integral) or self.probe < 0:
            raise ValueError("probe must be a nonnegative integer")
        if (
            isinstance(self.probe_through, bool)
            or not isinstance(self.probe_through, Integral)
            or self.probe_through < 0
        ):
            raise ValueError("probe_through must be a nonnegative integer")
        if (
            isinstance(self.confirmations, bool)
            or not isinstance(self.confirmations, Integral)
            or self.confirmations < 1
        ):
            raise ValueError("confirmations must be a positive integer")
        tolerances = (
            self.displacement_rtol,
            self.displacement_atol,
            self.phase_atol,
            self.duration_rtol,
            self.peak_rtol,
            self.loss_rtol,
            self.loss_atol,
            self.margin_factor,
            self.odd_atol,
            self.odd_rtol if self.odd_rtol is not None else 0.0,
        )
        if not all(not isinstance(x, bool) and isfinite(x) and x >= 0 for x in tolerances):
            raise ValueError("Tolerances must be finite and nonnegative")
        if self.odd_rtol is None and self.odd_atol:
            raise ValueError("Set odd_rtol to enable the odd amplitude check")

    def _compare(self, step, d, events, last, old, prior):
        odd_change = None
        if self.odd_rtol is not None:
            old, prior = _align_period(d, old, prior)
        gap = np.linalg.norm(d - old)
        if self.odd_rtol is not None:
            odd = np.linalg.norm(d[1::2])
            if min(odd, np.linalg.norm(old[1::2])) > self.odd_atol:
                # 保留偶次变化与新出现的高次项，仅将分母换成弱信号尺度。
                odd_change = float(gap / odd)
        phase, duration = _timing(prior, events)
        a, b = step.cycle, last.cycle
        peak = max(_relative(a.normal_peak, b.normal_peak), _relative(a.shear_peak, b.shear_peak))
        loss = abs(a.loss - b.loss)
        scale = max(np.linalg.norm(d), np.linalg.norm(old))
        # A large DC offset or a large tangential component can hide normal motion.
        # 各方向去掉直流再比较，绝对容差与位移同量纲。
        ac = np.linalg.norm(d[1:] - old[1:], axis=0)
        scales = np.maximum(np.linalg.norm(d[1:], axis=0), np.linalg.norm(old[1:], axis=0))
        rtol, atol = self.displacement_rtol, self.displacement_atol
        no_slip = a.sliding_fraction == b.sliding_fraction == 0
        # 两阶可能同时漏掉一个短接触。把距擦边的余量与跨阶变化放在同一力尺度上比较。
        margin = min(a.normal_margin, b.normal_margin)
        drift = abs(a.normal_margin - b.normal_margin)
        checks = (
            ("sequence", isfinite(phase)),
            ("phase", phase <= self.phase_atol),
            ("duration", duration <= self.duration_rtol),
            ("margin", not self.margin_factor or margin > self.margin_factor * drift),
            ("displacement", gap <= atol + rtol * scale),
            ("dynamic", np.all(ac <= atol + rtol * scales)),
            (
                "odd",
                self.odd_rtol is None or (odd_change is not None and odd_change <= self.odd_rtol),
            ),
            ("peak", peak <= self.peak_rtol),
            (
                "loss",
                no_slip or loss <= self.loss_atol + self.loss_rtol * max(abs(a.loss), abs(b.loss)),
            ),
        )
        failed = [name for name, ok in checks if not ok]
        return replace(
            step,
            coefficients=float(gap / (scale or 1.0)),
            dynamic=float(np.max(ac / np.where(scales > 0, scales, 1.0))),
            phase=phase,
            duration=duration,
            peak=peak,
            loss=_relative(a.loss, b.loss),
            odd_change=odd_change,
            matches=0 if failed else last.matches + 1,
            reason=",".join(failed) or "match",
        )

    def _probe_order(self, order):
        return max(int(order) + int(self.probe), int(self.probe_through))

    def _probe(self, solver, omega, b, law, config, step, d, events, options):
        """在探测阶上重投影并用同一个切线修正两次。Never seed the next solve from the probe."""
        h = self._probe_order(step.order)
        trial = solver.predict(
            omega,
            b[: h + 1],
            law,
            replace(config, harmonics=h),
            d,
            refine=True,
            krylov_order=options.get("krylov_order"),
            timing_hook=options.get("timing_hook"),
        )
        initial, first, error = trial.initial_error, trial.newton_error, trial.refined_error
        probe = ContactProbe(
            h, "residual", initial, error, newton_error=first, error=trial.tangent_error
        )
        if (
            trial.refined is None
            or error is None
            or first is None
            or not (error <= options.get("max_err", 1e-10) or error < min(initial, first))
        ):
            return probe
        cycle, switches = _inspect(
            law, trial.refined, matrix_free=options.get("krylov_order") is not None
        )
        check = self._compare(
            ContactStep(h, cycle, tuple(m for m, _ in switches)),
            trial.refined,
            switches,
            step,
            np.pad(d, ((0, h - step.order), (0, 0))),
            events,
        )
        return replace(
            probe,
            reason=check.reason,
            phase=check.phase,
            duration=check.duration,
            odd_change=check.odd_change,
        )

    def solve(
        self,
        solver,
        omega,
        amplitudes,
        law,
        config,
        *,
        initial=None,
        predict_order=None,
        expected_modes=None,
        on_step=None,
        on_skip=None,
        verify=None,
        **options,
    ):
        """Use ContactHarmonics.solve and reuse its response cache.

        By default equilibrium failures propagate. With max_skips, on_skip(h, error)
        receives each bypassed numerical failure. Only the last successful solution
        can initialize another order. Numerical errors in the optional probe
        veto a stop without erasing the completed equilibrium or supplying a seed.

        amplitudes has a real DC row followed by the forced harmonics, all within
        the first order. config sets the backend and a common sample count.
        predict_order(h) may give a new initial guess after the first order.
        Each correction is still compared with the previous equilibrium.
        expected_modes is an optional cyclic sequence from an independent orbit.
        on_step receives each immutable ContactStep, even if a later order fails.
        verify(solution, cycle) may check physical balances at each order. False
        stops the path before a probe or another solve, retaining the rejected step.
        """
        if not isinstance(law, Friction) or law.integration != "event" or law.a0 is not None:
            raise ValueError("Require a coupled event friction law")
        if tuple(law.DOF) != (0, 1):
            raise ValueError("Require tangential and normal ports in (0, 1) order")
        b = np.asarray(amplitudes, complex)
        start = self.orders[0]
        if b.ndim != 2 or not len(b) or len(b) > self.orders[-1] + 1 or b[start + 1 :].any():
            raise ValueError("All applied harmonics must fit the first order")
        if self.odd_rtol is not None and b[1::2].any():
            raise ValueError("The 2T check requires even forcing harmonics only")
        highest = self._probe_order(self.orders[-1])
        if config.samples <= 2 * highest:
            raise ValueError(
                "Samples must exceed twice the highest requested order including probe"
            )
        if expected_modes is not None:
            expected_modes = tuple(m for m, _ in groupby(expected_modes))
            if len(expected_modes) > 1 and expected_modes[0] == expected_modes[-1]:
                expected_modes = expected_modes[1:]
            if not expected_modes or not set(expected_modes) <= {
                "open",
                "elastic",
                "positive",
                "negative",
            }:
                raise ValueError("Invalid expected contact modes")
        b = np.pad(b, ((0, highest + 1 - len(b)), (0, 0)))
        if options.get("seed_order") is not None:
            raise ValueError("Use initial or include the lower order in orders")
        history, skipped = [], []
        restart = False
        old = prior = None
        seed = initial
        for i, h in enumerate(self.orders):
            if history:
                previous = np.pad(old, ((0, h + 1 - len(old)), (0, 0)))
                seed = previous if predict_order is None else predict_order(h)
            try:
                out = solver.solve(
                    omega, b[: h + 1], law, replace(config, harmonics=h), initial=seed, **options
                )
            except (ArithmeticError, SolverError, np.linalg.LinAlgError) as exc:
                # Need a new starting point plus all subsequent comparisons.
                # 没有已通过的种子或剩余预算不足时，保留原异常。
                remaining = len(self.orders) - i - 1
                if not history or len(skipped) >= self.max_skips or remaining <= self.confirmations:
                    raise
                skipped.append((h, str(exc)))
                if on_skip is not None:
                    on_skip(h, str(exc))
                restart = True
                continue
            d = out.displacement
            cycle, events = _inspect(law, d, matrix_free=options.get("krylov_order") is not None)
            step = ContactStep(
                h,
                cycle,
                tuple(m for m, _ in events),
                starts=tuple(float(t % tau) for _, t in events),
            )
            if restart:
                step = replace(step, reason="restart")
                restart = False
            elif history:
                step = self._compare(step, d, events, history[-1], previous, prior)
            if (
                expected_modes is not None
                and next(_rotations(expected_modes, step.modes), None) is None
            ):
                step = replace(step, reason="unexpected sequence", matches=0)
            # 未通过独立平衡检查的解不再用作高阶初值。
            valid = verify is None or verify(out, cycle)
            if not valid:
                step = replace(step, reason="verification", matches=0)
            elif step.matches >= self.confirmations and self._probe_order(h) > h:
                try:
                    probe = self._probe(solver, omega, b, law, config, step, d, events, options)
                except (np.linalg.LinAlgError, ArithmeticError, SolverError) as exc:
                    probe = ContactProbe(self._probe_order(h), "failed", None, None, error=str(exc))
                step = replace(step, probe=probe)
                if probe.reason != "match":
                    step = replace(step, reason="probe", matches=0)
            history.append(step)
            if on_step is not None:
                on_step(step)
            if not valid or step.matches >= self.confirmations:
                break
            old, prior = d, events
        return ContactRefinement(
            out, tuple(history), step.matches >= self.confirmations, tuple(skipped)
        )
