"""Analytic Fourier projection and derivatives for unilateral and symmetric stops."""

import math
from copy import copy
from functools import cached_property

import numpy as np

from ..events import closed_spans, find_crossings
from ..gap_arc import short_arc
from ..gap_first import cap_factors, geometry
from .fourier import basis, interval_matrix, normal_moment, sampled_basis, weights


def _parameter(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _event_parameter(value):
    parameter = _parameter(value)
    if not np.isfinite(parameter).all():
        raise ValueError("Event stiffness and gap must be finite")
    return parameter


class _EventChannel:
    """闭合区间的解析投影。Analytic force F = k W (X - g e₀) over the active intervals."""

    def __init__(self, pairs, stiffness, gap):
        nh = len(pairs)
        self._penetration = pairs.flatten()
        self._penetration[0] -= gap
        self._penetration[1] = 0.0
        self._stiffness = stiffness
        if nh == 2:
            self._first_harmonic(pairs, gap)
            return
        arc = short_arc(pairs, gap, np.sign(stiffness))
        if arc is not None:
            self._moments = arc.matrix()
            self._projected_penetration = arc.profile
            self._endpoint_basis = arc.crossings
            self._weighted_endpoints = arc.boundary
            self.force = stiffness * arc.profile
            return
        phases, moving, closed = find_crossings(
            np.sign(stiffness) * self._penetration.reshape(nh, 2)
        )
        left, right = closed_spans(closed)

        self._moments = np.zeros((2 * nh, 2 * nh))
        self._projected_penetration = np.zeros(2 * nh)
        if np.all(closed):
            np.fill_diagonal(self._moments, 1.0)
            self._moments[1, 1] = 0.0
            self._projected_penetration = self._penetration.copy()
        else:
            for start, end in zip(left, right):
                a, b = phases[start], phases[end]
                moment = interval_matrix(nh, a, b)
                self._moments += moment
                self._projected_penetration += normal_moment(
                    moment, self._penetration, a, b, pairs, gap=gap
                )

        ends = np.r_[left, right]
        signs = np.r_[-np.ones(len(left)), np.ones(len(right))]
        moving_end = moving[ends]
        moving_phases = phases[ends[moving_end]]
        signs = signs[moving_end]
        slope = basis(moving_phases, nh, order=1) @ self._penetration
        regular = slope != 0.0
        self._endpoint_basis = basis(moving_phases[regular], nh)
        # 在正则交点用 δθ = -δ(x - g)/∂θx。Lower and upper endpoints enter δW
        # with signs -1 and +1, respectively, as in Leibniz differentiation.
        self._weighted_endpoints = (
            weights(nh)[:, None] * self._endpoint_basis.T * (-signs[regular] / slope[regular])
        )
        self.force = stiffness * self._projected_penetration

    def _first_harmonic(self, pairs, gap):
        """Integrate in the frame of the smaller arc, without solving for roots."""
        sign = np.sign(self._stiffness)
        radius, complement, height = geometry(pairs[0, 0], *pairs[1], gap, sign)
        self._moments = np.zeros((4, 4))
        self._projected_penetration = np.zeros(4)
        self._endpoint_basis = np.empty((0, 4))
        self._weighted_endpoints = np.empty((4, 0))
        if height:
            cosine = abs(self._penetration[0]) / radius
            half = (
                math.acos(cosine)
                if cosine < 0.5
                else 2 * math.asin(math.sqrt(0.5 * (height / radius)))
            )
            sine = math.sin(half)
            mean, first = cap_factors(half, sine, cosine, small=half < 0.25)
            # Unit vector toward the center of the active (or subtracted) arc.
            side = -sign if complement else sign
            e = side * pairs[1] / radius
            self._moments[0, 0] = half
            self._moments[0, 2:] = sine * e
            self._moments[2:, 0] = 2 * sine * e
            self._moments[2:, 2:] = first * np.eye(2) + 2 * sine * cosine * np.outer(e, e)
            self._moments /= math.pi
            self._projected_penetration[0] = side * radius * (mean / math.pi)
            self._projected_penetration[2:] = pairs[1] * (first / math.pi)

            # Both endpoints contribute with sign(k)/|x'| to the tangent variation.
            tangent = np.array([-e[1], e[0]])
            ends = cosine * e + np.array([[-sine], [sine]]) * tangent
            self._endpoint_basis = np.column_stack((np.ones(2), np.zeros(2), ends))
            self._weighted_endpoints = (
                weights(2)[:, None] * self._endpoint_basis.T * (sign / (radius * sine))
            )
        if complement:
            self._moments = np.diag([1.0, 0.0, 1.0, 1.0]) - self._moments
            self._projected_penetration = self._penetration - self._projected_penetration
        self.force = self._stiffness * self._projected_penetration

    def jacobian(self):
        # 端点处力为零，一阶边界项消失。The zero force at each crossing gives F_X = k W.
        dx = self._stiffness * self._moments
        return dx, self._projected_penetration, -dx[:, 0]

    def directional(self, dx, dk, dg):
        penetration_direction = dx.copy()
        penetration_direction[0] -= dg
        endpoint_shift = self._endpoint_basis @ penetration_direction
        moment_direction = (self._weighted_endpoints * endpoint_shift) @ self._endpoint_basis
        derivative = dk * self._moments + self._stiffness * moment_direction
        # 再求导时，切线的边界项仍随端点移动。The moving endpoints contribute to D F_X.
        return derivative, self._moments @ penetration_direction, -derivative[:, 0]


class _DoubleEventChannel:
    """Project k [P(x,g) - P(-x,g)] with unit-stiffness unilateral maps."""

    def __init__(self, pairs, stiffness, gap):
        self._plus = _EventChannel(pairs, 1.0, gap)
        self._minus = _EventChannel(-pairs, 1.0, gap)
        if gap == 0 and not self._plus._penetration.any():
            # At rest the two coincident stops have unit total slope.
            # Split it evenly so the derivative with respect to g cancels.
            for channel in (self._plus, self._minus):
                np.fill_diagonal(channel._moments, 0.5)
                channel._moments[1, 1] = 0.0
        self._linear = gap == 0
        if self._linear:
            self._profile = self._plus._penetration.copy()
        else:
            self._profile = self._plus.force - self._minus.force
        self._stiffness = stiffness
        self.force = stiffness * self._profile

    def jacobian(self):
        # The reversal of x changes the sign of the lower-stop tangent.
        dx = self._stiffness * (self._plus._moments + self._minus._moments)
        if self._linear:
            dx = self._stiffness * interval_matrix(len(self._profile) // 2, 0, math.tau)
        dg = self._stiffness * (self._minus._moments[:, 0] - self._plus._moments[:, 0])
        return dx, self._profile, dg

    def directional(self, dx, dk, dg):
        # Use ±dx at the two moving boundaries, but the same gap increment.
        a, da, _ = self._plus.directional(dx, 0, dg)
        b, db, _ = self._minus.directional(-dx, 0, dg)
        upper = dk * self._plus._moments + self._stiffness * a
        lower = dk * self._minus._moments + self._stiffness * b
        if self._linear:
            # The fixed-gap map is exactly linear. Keep the mixed gap terms.
            identity = interval_matrix(len(self._profile) // 2, 0, math.tau)
            mixed = self._minus._moments[:, 0] - self._plus._moments[:, 0]
            zero = np.zeros_like(dx)
            ag = self._plus.directional(zero, 0, dg)[0]
            bg = self._minus.directional(zero, 0, dg)[0]
            return (
                dk * identity + self._stiffness * (ag + bg),
                identity @ dx + dg * mixed,
                lower[:, 0] - upper[:, 0],
            )
        return upper + lower, da - db, lower[:, 0] - upper[:, 0]


class _SampledChannel:
    def __init__(self, x, stiffness, gap, grid, projection):
        self._grid = grid
        self._projection = projection
        self._penetration = x - gap
        sample_force = stiffness * self._penetration
        self._active = sample_force > 0.0
        self._active_stiffness = np.where(self._active, stiffness, 0.0)
        self.force = projection @ np.maximum(sample_force, 0.0)

    def jacobian(self):
        active_projection = self._projection * self._active_stiffness
        return (
            active_projection @ self._grid,
            self._projection @ (self._active * self._penetration),
            -active_projection.sum(axis=1),
        )

    def directional(self, dx, dk, dg):
        # 对固定采样活跃集求导，F_X = P diag(k 1_{f>0}) B。
        # The sampled tangent holds the active set fixed. The ReLU slope at zero is chosen as zero.
        dprojection = self._projection * (self._active * dk)
        penetration_direction = self._grid @ dx - dg
        return (
            dprojection @ self._grid,
            self._projection @ (self._active * penetration_direction),
            -dprojection.sum(axis=1),
        )


class _GapProjection:
    def __init__(self, force, pairs, samples, *, event_channel=_EventChannel):
        nh, _, width = pairs.shape
        self._size = pairs.size
        self._slots = np.arange(self._size).reshape(2 * nh, width).T
        parameter = _event_parameter if force.integration == "event" else _parameter
        stiffness, gap = parameter(force.k), parameter(force.g)
        self._parameter_indices = tuple(
            i for i, value in enumerate((stiffness, gap)) if value.size == 1
        )
        self.parameters = tuple(("k", "g")[i] for i in self._parameter_indices)
        self._snapshot = None
        if force.integration == "event":
            # Keep values and shapes before broadcasting: scalar parameters
            # supply derivative columns even when all channel values coincide.
            self.pairs = pairs.copy()
            self._snapshot = stiffness.copy(), gap.copy()
            stiffness = np.broadcast_to(stiffness.reshape(-1), (width,))
            gap = np.broadcast_to(gap.reshape(-1), (width,))
            self._channels = [
                event_channel(channel, k, g)
                for channel, k, g in zip(np.moveaxis(pairs, -1, 0), stiffness, gap)
            ]
        else:
            grid, projection = sampled_basis(nh, samples)
            displacement = grid @ pairs.reshape(2 * nh, width)
            stiffness = np.broadcast_to(stiffness, (width, samples))
            gap = np.broadcast_to(gap, (width, samples))
            self._channels = [
                _SampledChannel(x, k, g, grid, projection)
                for x, k, g in zip(displacement.T, stiffness, gap)
            ]
        self.force = np.column_stack([channel.force for channel in self._channels]).reshape(
            pairs.shape
        )

    def matches(self, force, pairs):
        """Only identical local histories and parameters share event cuts."""
        return (
            self._snapshot is not None
            and force.integration == "event"
            and np.array_equal(self.pairs, pairs)
            and np.array_equal(self._snapshot[0], _parameter(force.k))
            and np.array_equal(self._snapshot[1], _parameter(force.g))
        )

    def saved_law(self, force):
        """Reconstruct sampled diagnostics with the parameters at projection time."""
        law = copy(force)
        law.integration = "event"
        law.k, law.g = self._snapshot
        return law

    @cached_property
    def jacobian(self):
        return self._assemble()

    def directional(self, direction):
        direction = np.asarray(direction, dtype=np.float64).reshape(
            self._size + len(self.parameters)
        )
        return self._assemble(direction)

    def _assemble(self, direction=None):
        jacobian = np.zeros((self._size, self._size + len(self.parameters)))
        parameter_direction = np.zeros(2)
        if direction is not None:
            parameter_direction[list(self._parameter_indices)] = direction[self._size :]
        for rows, channel in zip(self._slots, self._channels):
            if direction is None:
                dx, *parameters = channel.jacobian()
            else:
                dx, *parameters = channel.directional(direction[rows], *parameter_direction)
            jacobian[rows[:, None], rows] = dx
            for column, parameter in enumerate(self._parameter_indices, start=self._size):
                jacobian[rows, column] = parameters[parameter]
        return jacobian


def prepare(force, pairs, samples):
    """Prepare fixed-active-set or regular-contact derivatives for local channels."""
    return _GapProjection(force, pairs, samples)


def prepare_double_gap(force, pairs, samples, *, displacement=None):
    """Keep the original sampled law unless both stops use event integration."""
    if force.integration == "event":
        return _GapProjection(force, pairs, samples, event_channel=_DoubleEventChannel)
    from .sampled import prepare_double_gap as sampled

    return sampled(force, pairs, samples, displacement=displacement)
