"""Contact forces and displacement tangent actions for event-integrated stops."""

import numpy as np

from ..events import closed_spans, find_crossings
from ..gap import DoubleGap
from ..gap_arc import short_arc
from .fourier import IntervalAction, normal_moment
from .gap import _DoubleEventChannel, _event_parameter, _EventChannel


def _one_side(pairs, gap, sign):
    """Project signed penetration and sum interval spectra for the tangent."""
    arc = short_arc(pairs, gap, sign)
    if arc is not None:
        return arc.profile, arc
    nh = len(pairs)
    c = pairs.flatten()
    c[0] -= gap
    c[1] = 0.0
    phases, _, closed = find_crossings(sign * c.reshape(nh, 2))
    if np.all(closed):
        return c, IntervalAction(nh, 0.0, np.pi * 2)

    # A single convolution suffices for all closed panels on this side.
    # Keep the force panel-wise for the short-window cancellation correction.
    total = None
    result = np.zeros_like(c)
    for start, end in zip(*closed_spans(closed), strict=True):
        a, b = phases[start], phases[end]
        panel = IntervalAction(nh, a, b)
        result += normal_moment(panel, c, a, b, pairs, gap=gap)
        if total is None:
            total = panel
        else:
            total.kernel += panel.kernel
    return result, total


class _Action:
    def __init__(self, pairs, k, g, double):
        self.k = k
        n = len(pairs)
        if double and g == 0:
            self.force = k * pairs.flatten()
            self.force[1] = 0.0
            self.actions = (IntervalAction(n, 0.0, 2 * np.pi),)
            return
        if n == 2:
            # Retain the grazing-safe closed form and its constant-size tangent.
            side = (_DoubleEventChannel if double else _EventChannel)(pairs, k, g)
            self.force = side.force
            self.actions = (side.jacobian()[0],)
            self.k = 1.0
            return
        # Gap applies the stiffness inside the positive part. DoubleGap
        # applies it after subtracting two *unit* positive parts.
        profile, upper = _one_side(pairs, g, 1 if double else np.sign(k))
        lower = None
        if double:
            other, lower = _one_side(-pairs, g, 1)
            profile -= other
        self.force = k * profile
        self.actions = tuple(action for action in (upper, lower) if action is not None)

    def product(self, direction):
        out = np.zeros_like(self.force)
        for action in self.actions:
            out += action @ direction
        return self.k * out


class GapAction:
    """Freeze one local convolution per stop, scatter back into all port slots."""

    def __init__(self, force, pairs):
        self.force = np.zeros_like(pairs)
        self.channels = {}
        dofs = np.asarray(force.DOF).reshape(-1)
        stiffness, gaps = (
            np.broadcast_to(_event_parameter(p).reshape(-1), dofs.shape) for p in (force.k, force.g)
        )
        for i, k, g in zip(dofs, stiffness, gaps, strict=True):
            channel = _Action(pairs[:, :, i], k, g, type(force) is DoubleGap)
            self.force[:, :, i] = channel.force.reshape(-1, 2)
            self.channels[i] = channel

    def product(self, direction):
        result = np.zeros_like(self.force)
        for i, channel in self.channels.items():
            result[:, :, i] = channel.product(direction[:, :, i].ravel()).reshape(-1, 2)
        return result
