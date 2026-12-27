"""PyTorch event Fourier projection for a unilateral Jenkins contact."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import brentq

from ..events import closed_windows, find_crossings
from .gap import penetration_coefficients, project_over_intervals


@dataclass(frozen=True)
class FrictionInterval:
    start: float
    stop: float
    mode: str


def _series_value(pairs, angle, orders):
    phase = angle * orders
    return pairs[0, 0] + phase.cos() @ pairs[1:, 0] + phase.sin() @ pairs[1:, 1]


def _phase_derivative(pairs, orders):
    a, b = pairs[1:].unbind(dim=1)
    return torch.cat((pairs.new_zeros((1, 2)), torch.stack((orders * b, -orders * a), dim=1)))


def _implicit_phase(seed, equation, slope, orders, target=0.0):
    """隐式求导并保留数值根。Differentiate G(θ, p) = g(θ, p) - target(p) = 0.

    在正则事件处，θ_p = -G_p/G_θ。At a regular event, θ_p = -G_p/G_θ.
    """
    if not torch.is_grad_enabled():
        return equation.new_tensor(seed)
    anchor = equation.new_tensor(seed % math.tau)
    phase = anchor
    cutoff = 16 * torch.finfo(equation.dtype).eps * slope.detach().abs().sum()
    for _ in range(2):
        error = _series_value(equation, phase, orders) - target
        derivative = _series_value(slope, phase, orders)
        regular = derivative.abs() > cutoff
        safe = torch.where(regular, derivative, 1.0)
        # G - stopgrad(G) 数值恒为零，但保留导数。
        # Zero the primal correction while keeping its derivative in the AD graph.
        phase = phase - torch.where(regular, error - error.detach(), 0.0) / safe
    return equation.new_tensor(seed) + (phase - anchor)


def _periodic_stick_offset(bounds, fraction):
    """Fixed interval of the composition of scalar interval projections."""

    def clip(offset, left, right):
        if offset[0] < left[0]:
            return left
        if offset[0] > right[0]:
            return right
        return offset

    low, high = bounds[0]
    for left, right in bounds[1:]:
        low = clip(low, left, right)
        high = clip(high, left, right)
    return tuple((1 - fraction) * a + fraction * b for a, b in zip(low, high))


def _contact_panels(elastic, limit, windows, whole_period, stick_fraction):
    """跟踪粘滑分段的相位和历史量。Yield phase endpoints, mode, and stick offset.

    Stick T = E + c while -μN - E ≤ c ≤ μN - E. Slip follows T = ±μN.
    粘着保留 c，滑移跟随当前边界，分离使 T = 0。
    """
    orders = torch.arange(1, len(elastic), dtype=elastic.dtype, device=elastic.device)
    bounds = (-elastic - limit, -elastic + limit)
    rates = tuple(_phase_derivative(bound, orders) for bound in bounds)
    accelerations = tuple(_phase_derivative(rate, orders) for rate in rates)

    # 求 c_bound′(θ) = 0 将摩擦边界分成单调段。
    # Turning points split the offset bounds into monotone arcs.
    turns = {}
    for side, rate in enumerate(rates):
        phases, moving, _ = find_crossings(rate.detach().cpu().double().numpy(), slip_rate=True)
        for phase in phases[moving]:
            turns.setdefault(float(phase % math.tau), set()).add(side)
    turns.update({phase + math.tau: sides for phase, sides in turns.items()})
    unwrapped_turns = sorted(turns)

    n = np.arange(1, len(elastic))
    detached = torch.stack(bounds).detach().cpu().double().numpy()
    detached_elastic = elastic.detach().cpu().double().numpy()

    def evaluate(coefficients, phase):
        angle = (phase % math.tau) * n
        cosine = coefficients[..., 1:, 0] @ np.cos(angle)
        sine = coefficients[..., 1:, 1] @ np.sin(angle)
        return coefficients[..., 0, 0] + cosine + sine

    for start, stop, start_phase, stop_phase in windows:
        knots = [start, *(phase for phase in unwrapped_turns if start < phase < stop), stop]
        phases, limits = [], []
        for index, knot in enumerate(knots):
            if not whole_period and index in (0, len(knots) - 1):
                # 重接触时 N = 0，两条摩擦边界合为 c = -E。
                # At recontact both bounds equal -E, giving zero initial traction.
                angle = start_phase if index == 0 else stop_phase
                shared = (
                    -float(evaluate(detached_elastic, knot)),
                    -_series_value(elastic, angle, orders),
                )
                limits.append((shared, shared))
            else:
                # Coincident extrema share a cut but can move independently.
                extrema = {
                    side: _implicit_phase(knot, rates[side], accelerations[side], orders)
                    for side in sorted(turns.get(knot, ()))
                }
                angle = next(iter(extrema.values()), elastic.new_tensor(knot))
                numeric = evaluate(detached, knot)
                limits.append(
                    tuple(
                        (float(value), _series_value(bound, extrema.get(side, angle), orders))
                        for side, (value, bound) in enumerate(zip(numeric, bounds))
                    )
                )
            phases.append(angle)

        offset = _periodic_stick_offset(limits, stick_fraction) if whole_period else limits[0][0]
        for index, (left, right) in enumerate(zip(knots[:-1], knots[1:])):
            a, b = phases[index : index + 2]
            lower, upper = limits[index + 1]
            if lower[0] <= offset[0] <= upper[0]:
                yield left, right, a, b, 0, offset[1]
                continue

            side = int(offset[0] > upper[0])
            next_offset = limits[index + 1][side]
            before = limits[index][side][0] - offset[0]
            after = next_offset[0] - offset[0]
            if before < 0 < after or after < 0 < before:

                def level(phase):
                    if phase == left:
                        return before
                    if phase == right:
                        return after
                    return evaluate(detached[side], phase) - offset[0]

                crossing = brentq(level, left, right, xtol=5e-15)
                angle = _implicit_phase(crossing, bounds[side], rates[side], orders, offset[1])
                if left < crossing:
                    yield left, crossing, a, angle, 0, offset[1]
            else:
                crossing, angle = left, a
            if crossing < right:
                yield crossing, right, angle, b, 2 * side - 1, None
            offset = next_offset


def _prepare(
    tangential_pairs, normal_pairs, tangential_stiffness, friction_coefficient, stick_fraction
):
    if tangential_pairs.shape != normal_pairs.shape:
        raise ValueError("tangential and normal pairs must have the same shape (H + 1, 2)")
    if not 0 <= stick_fraction <= 1:
        raise ValueError("stick_fraction must be between 0 and 1")
    if tangential_pairs.dtype not in (torch.float32, torch.float64):
        raise ValueError("use float64 or float32 Fourier pairs")
    normal = penetration_coefficients(normal_pairs.to(tangential_pairs), 0.0)
    stiffness = torch.as_tensor(
        tangential_stiffness, dtype=normal.dtype, device=normal.device
    ).reshape(())
    friction = torch.as_tensor(
        friction_coefficient, dtype=normal.dtype, device=normal.device
    ).reshape(())
    stiffness_value = stiffness.detach().item()
    if stiffness_value < 0 or friction.detach().item() < 0:
        raise ValueError("tangential stiffness and friction coefficient must be nonnegative")
    # 去掉切向位移的直流偏移。A rigid shift leaves the traction history unchanged.
    elastic = stiffness * torch.cat((normal.new_zeros((1, 2)), tangential_pairs[1:]), dim=0)
    limit = friction * normal
    if stiffness_value == 0:
        limit = limit * 0.0
    windows, whole = closed_windows(normal.detach().cpu().double().numpy())
    orders = torch.arange(1, len(normal), dtype=normal.dtype, device=normal.device)
    rate = _phase_derivative(normal, orders)
    if whole:
        phased = [(0.0, math.tau, normal.new_tensor(0.0), normal.new_tensor(math.tau))]
    else:
        phased = [
            (
                start,
                stop,
                _implicit_phase(start, normal, rate, orders),
                _implicit_phase(stop, normal, rate, orders),
            )
            for start, stop in windows
        ]
    return elastic, normal, limit, phased, whole


def project_friction(
    tangential_pairs,
    normal_pairs,
    tangential_stiffness,
    friction_coefficient,
    *,
    stick_fraction=0.5,
):
    """Return tangential and normal force coefficients for one periodic contact.

    Both inputs use [DC, 0], [cos1, sin1], ... . The normal input is the
    unclipped trial force N0 + kn*y. All-stick memory selects stick_fraction
    of its admissible interval, measured from the lower force-offset bound.
    At regular switches the projection supports PyTorch differentiation.
    """
    shear, reaction, _ = _project(
        tangential_pairs, normal_pairs, tangential_stiffness, friction_coefficient, stick_fraction
    )
    return shear, reaction


def _project(
    tangential_pairs, normal_pairs, tangential_stiffness, friction_coefficient, stick_fraction
):
    """Also report continuous contact for the preload-relative equilibrium equation."""
    elastic, normal, limit, windows, whole = _prepare(
        tangential_pairs, normal_pairs, tangential_stiffness, friction_coefficient, stick_fraction
    )
    if not windows:
        return (elastic + limit) * 0.0, normal * 0.0, False

    panels = list(_contact_panels(elastic, limit, windows, whole, stick_fraction))
    left = torch.stack([panel[2] for panel in panels])
    right = torch.stack([panel[3] for panel in panels])
    dc = elastic.new_zeros(elastic.shape)
    dc[0, 0] = 1.0
    local_force = torch.stack(
        [mode * limit if mode else elastic + offset * dc for _, _, _, _, mode, offset in panels]
    )
    normal_force = normal
    if not whole:
        first = torch.stack([window[2] for window in windows])
        last = torch.stack([window[3] for window in windows])
        normal_force = project_over_intervals(normal, first, last)
    shear = project_over_intervals(local_force, left, right)
    if float(torch.as_tensor(friction_coefficient).detach()) == 0 and not elastic.detach().any():
        # At rest a collapsed friction cone cannot support an elastic tangent.
        shear = (elastic + limit) * 0.0
    return shear, normal_force, whole


@torch.no_grad()
def friction_intervals(
    tangential_pairs,
    normal_pairs,
    tangential_stiffness,
    friction_coefficient,
    *,
    stick_fraction=0.5,
):
    """Return the contact modes over [0, 2π] in ordinary phase radians."""
    elastic, _, limit, windows, whole = _prepare(
        tangential_pairs, normal_pairs, tangential_stiffness, friction_coefficient, stick_fraction
    )
    modes = {-1: "negative_slip", 0: "stick", 1: "positive_slip"}
    closed = []
    for start, stop, _, _, mode, _ in _contact_panels(
        elastic, limit, windows, whole, stick_fraction
    ):
        if start < math.tau:
            closed.append((start, min(stop, math.tau), modes[mode]))
        if stop > math.tau:
            closed.append((max(start - math.tau, 0.0), stop - math.tau, modes[mode]))

    timeline = []
    cursor = 0.0
    for start, stop, mode in sorted(closed):
        if start > cursor:
            timeline.append(FrictionInterval(cursor, start, "open"))
        if timeline and timeline[-1].mode == mode and timeline[-1].stop == start:
            start = timeline.pop().start
        timeline.append(FrictionInterval(start, stop, mode))
        cursor = stop
    if cursor < math.tau:
        timeline.append(FrictionInterval(cursor, math.tau, "open"))
    return tuple(timeline)
