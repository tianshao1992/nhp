"""Time-domain replay of prescribed motion for a periodically opening Jenkins slider.

This diagnostic does not call the event detector or solve for a new periodic orbit.
"""

from dataclasses import dataclass
from math import tau
from numbers import Real

import numpy as np

from ..forces import Friction
from .contact_order import _timing


@dataclass(frozen=True)
class ContactReplay:
    """Switch times are right endpoints in radians, work uses the input units."""

    events: tuple[tuple[str, float], ...]
    loss: float
    normal_peak: float
    samples: int
    visits: int
    levels: int
    phase_span: float | None = None
    relative_span: float | None = None


_NAMES = ("open", "elastic", "positive", "negative")


def _increments(q, phase, values):
    """Avoid subtracting nearly equal displacements on very short intervals."""
    before = np.roll(phase, 1)
    before[0] -= tau
    step = phase - before
    if np.any(step <= 0):
        raise ArithmeticError("Refinement exhausted phase resolution")
    change = values - np.roll(values, 1, axis=0)
    # Use the half-angle difference on fine panels. Limit temporary matrices
    # for high orders. q_h is the physical amplitude a - i b, not half of it.
    ids = np.flatnonzero(step < 1e-4)
    h = np.arange(1, len(q))
    block = max(1, 65536 // len(h))
    for first in range(0, len(ids), block):
        i = ids[first : first + block]
        half = step[i] * 0.5
        center = before[i] + half
        factor = -2 * np.sin(np.outer(half, h)) * np.exp(1j * np.outer(center, h))
        change[i] = (factor @ q[1:]).imag
    return change


def _traverse(values, change, kx, ky, preload, mu):
    trial = preload + ky * values[:, 1]
    cut = int(np.argmin(trial))
    if trial[cut] >= 0:
        raise ValueError("Need a sampled open interval to reset friction memory")
    n = len(trial)
    normal = np.maximum(trial, 0.0)
    limits = mu * normal
    # The tangent spring resets at re-entry. Only the compressed fraction
    # of the chord contributes to tangential motion or friction work.
    before = np.roll(trial, 1)
    crossing = (before > 0) != (trial > 0)
    part = np.ones(n)
    part[crossing] = np.maximum(trial[crossing], before[crossing]) / abs(
        trial[crossing] - before[crossing]
    )
    travel = part * change[:, 0]
    dx = kx * travel
    mode = np.zeros(n, dtype=np.int8)
    shear = np.zeros(n)
    # Slack to each yield bound. Near a reversal, comparing the increments
    # directly avoids subtracting two large forces having nearly equal values.
    upper = lower = force = 0.0
    for i in range(cut + 1, cut + n):
        j = i if i < n else i - n
        bound = limits[j]
        if not bound:
            upper = lower = force = 0.0
            continue
        upper += part[j] * change[j, 2]
        lower += part[j] * change[j, 3]
        if upper < 0 and lower < 0:
            raise ArithmeticError("Inconsistent shear bounds near lift-off")
        if upper < 0:
            force, upper, lower, mode[j] = bound, 0.0, 2 * bound, 2
        elif lower < 0:
            force, upper, lower, mode[j] = -bound, 2 * bound, 0.0, 3
        else:
            force = max(-bound, min(bound, force + dx[j]))
            mode[j] = 1
        shear[j] = force
    loss = 0.5 * (shear + np.roll(shear, 1)) @ travel
    return mode, loss, normal.max()


def _near_turns(increments):
    # A change of sign brackets an extremum between two panels. A flat
    # chord can straddle the extremum exactly. Ignore constant plateaus.
    signs = np.sign(increments)
    turn = signs != np.roll(signs, -1)
    return turn | np.roll(turn, 1)


def _resolution(phase, mode, indices):
    """Measure local grid spans at *observed* switches, including the seam."""
    step = phase - np.roll(phase, 1)
    step[0] += tau
    previous = indices - 1
    # A change from slip to stick uses the sign of the yield increment.
    # The extremum can lie on either of the two consecutive chords.
    reversal = (mode[previous] >= 2) & (mode[indices] == 1)
    spans = step[indices] + reversal * step[previous]
    times = phase[indices]
    duration = np.roll(times, -1) - times
    duration[-1] += tau
    ratio = (spans + np.roll(spans, -1)) / duration
    return float(spans.max()), float(ratio.max())


def replay_contact(
    law,
    displacement,
    *,
    samples=4096,
    levels=18,
    offset=0.0,
    turn_levels=0,
    max_samples=262144,
    resolution=None,
    extra_levels=8,
):
    """Replay the time history of a two-axis, periodically opening contact.

    Input shape (H+1, 2), amplitudes a - i b, in the units of law. Start on
    a uniform grid shifted by offset sample spacings. Bisect each observed
    transition and its two neighbor panels. Optionally refine near extrema
    of the trial normal force and elastic yield margins for the first
    turn_levels rounds. Use levels=0 for the uniform baseline.

    Optional resolution=(phase_step_rad, interval_fraction) keeps the given
    depth as a floor and allows up to extra_levels further bisections of
    all switches and their neighbors. Require observed switches,
    local grid spans and consecutive history changes within both limits.
    Raise ArithmeticError if the budget cannot establish that resolution.
    The spans measure mesh spacing, not a bound on inherited slider error.

    A small energy error or identical counts cannot certify completeness.
    Entire short excursions can fall between samples. Compare offsets,
    starting grids and an independent event calculation. This is a CPU
    diagnostic for prescribed motion, not a differentiable force model.
    """
    if not isinstance(law, Friction) or law.a0 is not None:
        raise ValueError("Expected coupled Jenkins contact with two local axes")
    kx, ky, preload, mu = map(float, (law.kx, law.ky, law.n0, law.mu))
    if not np.isfinite([kx, ky, preload, mu]).all() or min(kx, ky, mu) <= 0:
        raise ValueError("Need positive stiffnesses, friction and finite preload")
    q = np.asarray(displacement)
    if (
        q.ndim != 2
        or q.shape[1] != 2
        or len(q) < 2
        or q.dtype.kind not in "fiuc"
        or not np.isfinite(q).all()
        or q[0].imag.any()
    ):
        raise ValueError("Expected finite (H+1, 2) amplitudes with real DC and H >= 1")
    if (
        any(type(x) is not int for x in (samples, levels, turn_levels, max_samples))
        or samples < 2 * len(q) - 1
        or samples > max_samples
        or type(extra_levels) is not int
        or extra_levels < 0
        or not 0 <= turn_levels <= levels
        or not 0 <= offset < 1
    ):
        raise ValueError("Check sampling budget, phase offset and refinement levels")
    if resolution is not None and (
        not isinstance(resolution, tuple)
        or len(resolution) != 2
        or any(
            isinstance(v, bool) or not isinstance(v, Real) or not 0 < v < float("inf")
            for v in resolution
        )
        or resolution[1] >= 1
    ):
        raise ValueError("Expected resolution=(positive phase step, fraction between 0 and 1)")
    q = q.astype(complex, copy=False)
    # Project the two elastic margins in coefficient space. If one margin
    # is identically constant, avoid creating slip by separately rounding
    # two equal force increments at a re-entry.
    bound = (mu * ky) * q[:, 1]
    elastic = kx * q[:, 0]
    q = np.column_stack((q, bound - elastic, bound + elastic))
    if not np.isfinite(q).all():
        raise ArithmeticError("Nonfinite yield margins")
    phase = (np.arange(samples) + offset) * (tau / samples)
    z = q * np.exp(1j * phase[0] * np.arange(len(q)))[:, None]
    z[0] *= 2.0
    values = np.fft.irfft(z, n=samples, axis=0) * (samples / 2)
    last = ()
    visits = 0
    ceiling = levels if resolution is None else levels + extra_levels
    for level in range(ceiling + 1):
        visits += len(phase)
        with np.errstate(over="raise", invalid="raise"):
            change = _increments(q, phase, values)
            mode, work, peak = _traverse(values, change, kx, ky, preload, mu)
        if not np.isfinite([work, peak]).all():
            raise ArithmeticError("Nonfinite contact replay")
        edges = mode != np.roll(mode, 1)
        selected = edges | np.roll(edges, 1) | np.roll(edges, -1)
        if level < turn_levels:
            for inc in change[:, 1:].T:
                selected |= _near_turns(inc)
        finished = level == ceiling or not selected.any()
        if finished or (resolution is not None and level >= levels - 1):
            indices = np.flatnonzero(edges)
            events = tuple((_NAMES[mode[i]], float(phase[i])) for i in indices)
            span, fraction = _resolution(phase, mode, indices) if events else (None, None)
            if resolution is None:
                ready = True
            elif events and last and level >= levels:
                limit, relative = resolution
                phase_change, duration_change = _timing(last, events)
                ready = (
                    max(span, phase_change) <= limit and max(fraction, duration_change) <= relative
                )
            else:
                ready = False
            if ready:
                return ContactReplay(
                    events or (("open", 0.0),),
                    float(work),
                    float(peak),
                    len(phase),
                    visits,
                    level,
                    span,
                    fraction,
                )
            if finished:
                raise ArithmeticError("Observed switches did not meet requested grid resolution")
            last = events
        if len(phase) + selected.sum() > max_samples:
            raise ArithmeticError("Contact replay sample budget exceeded")
        left = np.roll(phase, 1)
        left[0] -= tau
        mid = (0.5 * (left[selected] + phase[selected])) % tau
        new = np.polynomial.polynomial.polyval(np.exp(1j * mid), q).real.T
        phase = np.concatenate((phase, mid))
        order = np.argsort(phase)
        phase = phase[order]
        values = np.vstack((values, new))[order]
