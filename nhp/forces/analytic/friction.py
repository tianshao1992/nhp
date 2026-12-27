"""Analytic first and second directional tangents of periodic Jenkins contact."""

from copy import copy
from dataclasses import dataclass
from math import tau

import numpy as np
from scipy.optimize import brentq

from ..events import closed_windows, find_crossings
from .fourier import IntervalAction, basis, interval_matrix, normal_moment, weights


@dataclass(frozen=True)
class _Series:
    coefficients: np.ndarray
    jacobian: np.ndarray


@dataclass(frozen=True, eq=False)
class _Phase:
    value: float
    guard: str | None = None
    order: int = 0
    target: "_Offset | None" = None


@dataclass(frozen=True, eq=False)
class _Offset:
    value: float
    samples: tuple[tuple[float, str, _Phase], ...]


@dataclass(frozen=True)
class _Panel:
    left: _Phase
    right: _Phase
    law: str
    offset: _Offset | None = None


def _evaluate(coefficients, phase):
    pairs = coefficients.reshape(-1, 2)
    angle = (phase % tau) * np.arange(1, len(pairs))
    return float(pairs[0, 0] + np.cos(angle) @ pairs[1:, 0] + np.sin(angle) @ pairs[1:, 1])


def _turns(laws):
    roots = []
    for name in ("lower", "upper"):
        pairs = laws[name].coefficients.reshape(-1, 2)[1:]
        orders = np.arange(1, len(pairs) + 1)
        slopes = np.vstack(
            ([0.0, 0.0], np.column_stack((orders * pairs[:, 1], -orders * pairs[:, 0])))
        )
        phases, crossing, _ = find_crossings(slopes, slip_rate=True)
        for phase in phases[crossing]:
            angle = float(phase % tau)
            roots.append((0.0 if min(angle, tau - angle) < 1e-12 else angle, name))
    knots = {}
    last = None
    for angle, name in sorted(roots):
        if last is not None and angle - last < 1e-12:
            knots[last][name] = _Phase(angle, name, 1)
        else:
            last = angle
            knots[last] = {name: _Phase(angle, name, 1)}
    knots.update(
        {
            angle + tau: {name: _Phase(root.value + tau, name, 1) for name, root in sides.items()}
            for angle, sides in knots.items()
        }
    )
    return knots


def _periodic_offset(limits):
    def clip(offset, lower, upper):
        if offset.value < lower.value:
            return lower
        if offset.value > upper.value:
            return upper
        return offset

    lower, upper = limits[0]
    for left, right in limits[1:]:
        lower = clip(lower, left, right)
        upper = clip(upper, left, right)
    if lower is upper:
        return lower
    samples = tuple(
        (0.5 * weight, name, phase)
        for source in (lower, upper)
        for weight, name, phase in source.samples
    )
    return _Offset(0.5 * lower.value + 0.5 * upper.value, samples)


def _switch(phase, earlier, later):
    # 入滑移由 c_bound(θ) = c_stick 定位。Slip starts when the bound reaches the stick offset.
    # 滑移释放在边界极值处，力及其一阶参数导数连续。
    # At release, traction and its first parameter derivative agree at the extremum.
    if earlier[2] == "elastic" and later[2] != "elastic":
        guard = "lower" if later[2] == "negative" else "upper"
        return _Phase(phase, guard, target=earlier[3])
    return _Phase(phase)


def _contact_panels(laws, windows, whole):
    turns = _turns(laws)
    bounds = ("lower", "upper")
    for start, stop in windows:
        knots = [start, *sorted(phase for phase in turns if start < phase < stop), stop]
        limits = []
        for index, knot in enumerate(knots):
            if not whole and index in (0, len(knots) - 1):
                # At N=0 the two Coulomb edges share the same recontact history.
                phase = _Phase(knot, "normal")
                offset = -_evaluate(laws["elastic"].coefficients, knot)
                sample = _Offset(offset, ((-1.0, "elastic", phase),))
                limits.append((sample, sample))
                continue
            roots = turns.get(knot, {})
            default = next(iter(roots.values()), _Phase(knot))
            limits.append(
                tuple(
                    _Offset(
                        _evaluate(laws[name].coefficients, knot),
                        ((1.0, name, roots.get(name, default)),),
                    )
                    for name in bounds
                )
            )

        offset = _periodic_offset(limits) if whole else limits[0][0]
        panels = []

        def append(left, right, name, history=None):
            if right <= left:
                return
            if panels and panels[-1][2] == name and panels[-1][3] is history:
                left = panels.pop()[0]
            panels.append((left, right, name, history))

        for index, (left, right) in enumerate(zip(knots[:-1], knots[1:])):
            low, high = limits[index + 1]
            if low.value <= offset.value <= high.value:
                append(left, right, "elastic", offset)
                continue
            side = int(offset.value > high.value)
            next_offset = limits[index + 1][side]
            before = limits[index][side].value - offset.value
            after = next_offset.value - offset.value
            crossing = left
            if before < 0 < after or after < 0 < before:
                coefficients = laws[bounds[side]].coefficients

                def level(phase):
                    if phase == left:
                        return before
                    if phase == right:
                        return after
                    return _evaluate(coefficients, phase) - offset.value

                crossing = brentq(level, left, right, xtol=5e-15)
            append(left, crossing, "elastic", offset)
            append(crossing, right, "positive" if side else "negative")
            offset = next_offset

        if whole:
            first = _switch(start, panels[-1], panels[0])
            last = _Phase(stop, first.guard, first.order, first.target)
        else:
            first, last = _Phase(start, "normal"), _Phase(stop, "normal")
        ends = [
            first,
            *(_switch(right[0], left, right) for left, right in zip(panels[:-1], panels[1:])),
            last,
        ]
        for panel, left, right in zip(panels, ends[:-1], ends[1:]):
            yield _Panel(left, right, panel[2], panel[3])


class _FrictionDerivatives:
    """解析求事件相位和历史偏置的导数。Differentiate event phases and stick offsets."""

    def __init__(self, result, direction=None):
        self.result = result
        self.direction = direction
        self.changes = None if direction is None else result._coefficient_changes(direction)
        self.phases = {}
        self.offsets = {}

    def _basis(self, phase, order=0):
        return basis(phase.value % tau, self.result.nh, order)

    def phase(self, phase, second=False):
        key = phase, second
        if key not in self.phases:
            self.phases[key] = self._phase(phase, second)
        return self.phases[key]

    def _phase(self, phase, second):
        # y = [X, p]，事件方程 G = g(θ, y) - c(y) 给出 θ_y = -G_y/G_θ。
        # Compute the root gradient at fixed event topology and with a nonzero slope.
        zero = self.result.zero
        if phase.guard is None:
            return zero, zero
        law = self.result.laws[phase.guard]
        b = self._basis(phase, phase.order)
        b1 = self._basis(phase, phase.order + 1)
        slope = b1 @ law.coefficients
        scale = self.result.orders ** (phase.order + 1) @ np.abs(law.coefficients)
        cutoff = 16 * np.finfo(float).eps * scale
        if abs(slope) <= cutoff:
            if self.direction is not None:
                raise ValueError("second friction derivative is undefined at a degenerate event")
            # 退化根的一阶采用固定相位。First order uses a fixed phase at this limit.
            return zero, zero
        target_jac, target_change = self.offset(phase.target)
        gradient = (target_jac - b @ law.jacobian) / slope
        if not second or self.direction is None:
            return gradient, zero
        shift = gradient @ self.direction
        b2 = self._basis(phase, phase.order + 2)
        slope_change = b1 @ law.jacobian @ self.direction + (b2 @ law.coefficients) * shift
        partial_change = b @ self.changes[phase.guard] + (b1 @ law.jacobian) * shift - target_change
        # 沿 v 对 G_θ θ_y + G_y = 0 再求导。
        # D_v θ_y = -(D_v G_y + θ_y D_v G_θ)/G_θ.
        return gradient, -(partial_change + gradient * slope_change) / slope

    def offset(self, offset):
        if offset is None:
            return self.result.zero, self.result.zero
        if offset not in self.offsets:
            total = np.zeros_like(self.result.zero)
            change = np.zeros_like(total)
            for weight, name, phase in offset.samples:
                law = self.result.laws[name]
                b, b1 = self._basis(phase), self._basis(phase, 1)
                explicit = b @ law.jacobian
                rate = b1 @ law.coefficients
                stationary = phase.guard == name and phase.order == 1
                # 历史量 c_y = ∂_y g + g_θ θ_y，边界极值处 g_θ = 0。
                # A stored offset includes its source-phase derivative unless g_θ vanishes.
                if stationary and self.direction is None:
                    total += weight * explicit
                    continue
                gradient, phase_change = self.phase(phase, second=not stationary)
                total += weight * (explicit if stationary else explicit + rate * gradient)
                if self.direction is not None:
                    shift = gradient @ self.direction
                    tangent_change = b @ self.changes[name] + (b1 @ law.jacobian) * shift
                    if not stationary:
                        rate_change = b1 @ law.jacobian @ self.direction
                        rate_change += (self._basis(phase, 2) @ law.coefficients) * shift
                        tangent_change += rate_change * gradient + rate * phase_change
                    change += weight * tangent_change
            self.offsets[offset] = total, change
        return self.offsets[offset]


def _scalar(value):
    return float(value.detach()) if hasattr(value, "detach") else float(value)


class _FrictionProjection:
    def __init__(self, force, pairs, matrix_free):
        prescribed = force.a0 is not None
        self.shape = pairs.shape
        self.nh = max(len(pairs), 2) if prescribed else len(pairs)
        self.parameters = ("kx", "ky", "n0", "mu", "a0") if prescribed else ("kx", "ky", "n0", "mu")
        self.parameter_values = tuple(_scalar(getattr(force, p)) for p in self.parameters)
        # 输入可被原位改写。Keep a value snapshot, never a view of mutable Torch storage.
        self.pairs = pairs.copy()
        self.phase = _scalar(force.phase)
        self.orders = np.repeat(np.arange(self.nh, dtype=float), 2)
        kt, kn, preload, mu = self.parameter_values[:4]
        if not np.isfinite(self.parameter_values).all() or kt < 0 or mu < 0:
            raise ValueError("friction parameters must be finite, with nonnegative kx and mu")
        # Zero derivative columns for a matrix-free projection. All event logic is shared.
        size = 0 if matrix_free else pairs.size + len(self.parameters)
        self._moment = IntervalAction if matrix_free else interval_matrix
        self.zero = np.zeros(size)
        self.dc = np.zeros(2 * self.nh)
        self.dc[0] = 1.0
        self._parameter_jac = np.eye(len(self.parameters), size, k=pairs.size)
        kt_y, kn_y, preload_y, mu_y = self._parameter_jac[:4]

        self._tangential = np.zeros((2 * self.nh, size))
        self._vertical = np.zeros_like(self._tangential)
        width = pairs.shape[-1]
        if matrix_free:
            tangential, vertical = _motions(pairs)
        else:
            rows = np.arange(2, 2 * len(pairs))
            self._tangential[rows, width * rows] = 1.0
            if not prescribed:
                rows = np.r_[0, rows]
                self._vertical[rows, width * rows + 1] = 1.0
            inputs = np.r_[pairs.ravel(), self.parameter_values]
            tangential = self._tangential @ inputs
            vertical = self._vertical @ inputs
        normal = preload * self.dc + kn * vertical
        normal_jac = np.outer(self.dc, preload_y) + kn * self._vertical + np.outer(vertical, kn_y)
        if prescribed:
            basis = np.asarray(force.normal_basis())
            normal[2:4] = self.parameter_values[-1] * basis
            normal_jac[2:4] = np.outer(basis, self._parameter_jac[-1])
        elastic = _Series(kt * tangential, kt * self._tangential + np.outer(tangential, kt_y))
        limit_scale = mu if kt else 0.0
        limit_jac = mu * normal_jac + np.outer(normal, mu_y) if kt else np.zeros_like(normal_jac)
        limit = _Series(limit_scale * normal, limit_jac)
        self.laws = {
            "normal": _Series(normal, normal_jac),
            "elastic": elastic,
            "negative": _Series(-limit.coefficients, -limit.jacobian),
            "positive": limit,
            "lower": _Series(
                -elastic.coefficients - limit.coefficients, -elastic.jacobian - limit.jacobian
            ),
            "upper": _Series(
                -elastic.coefficients + limit.coefficients, -elastic.jacobian + limit.jacobian
            ),
        }
        windows, whole = closed_windows(normal.reshape(-1, 2))
        self._whole = whole
        shear = list(_contact_panels(self.laws, windows, whole)) if windows else []
        reaction = (
            []
            if prescribed
            else [
                _Panel(
                    _Phase(a, None if whole else "normal"),
                    _Phase(b, None if whole else "normal"),
                    "normal",
                )
                for a, b in windows
            ]
        )
        self._blocks = tuple(
            tuple(
                (panel, self._moment(self.nh, panel.left.value, panel.right.value))
                for panel in group
            )
            for group in (shear, reaction)[:width]
        )
        self._weights = weights(self.nh)
        self.force, self.jacobian = self._project()

    def panels(self, coordinate):
        """Yield a complete cycle of physical traction, including zero-force gaps.

        (left, right, law, coefficients, moment). 跨零接触使用连续展开的相位。
        The normal force includes preload. Treat coefficient and moment arrays as read-only.
        """
        blocks = self._blocks[coordinate]
        if not blocks:
            yield 0.0, tau, "open", np.zeros_like(self.dc), self._moment(self.nh, 0, tau)
            return
        for i, (panel, moment) in enumerate(blocks):
            left, right = panel.left.value, panel.right.value
            c = self.laws[panel.law].coefficients
            if panel.offset is not None:
                c = c + panel.offset.value * self.dc
            yield left, right, panel.law, c, moment
            stop = blocks[(i + 1) % len(blocks)][0].left.value
            if i == len(blocks) - 1:
                stop += tau
            if stop > right:
                yield (
                    right,
                    stop,
                    "open",
                    np.zeros_like(self.dc),
                    self._moment(self.nh, right, stop),
                )

    def matches(self, force, pairs):
        """Only reuse the same event problem. No tolerance near a switch."""
        return (
            force.integration == "event"
            and (force.a0 is None) == (self.shape[-1] == 2)
            and _scalar(force.phase) == self.phase
            and self.parameter_values == tuple(_scalar(getattr(force, p)) for p in self.parameters)
            and np.array_equal(self.pairs, pairs)
        )

    def saved_law(self, force):
        """恢复投影时的参数。Reconstruct diagnostics even after in-place parameter changes."""
        law = copy(force)
        law.phase, law.a0 = self.phase, None
        for name, value in zip(self.parameters, self.parameter_values, strict=True):
            setattr(law, name, value)
        return law

    def _coefficient_changes(self, direction):
        kt, _, _, mu = self.parameter_values[:4]
        kt_y, kn_y, _, mu_y = self._parameter_jac[:4]
        elastic = (kt_y @ direction) * self._tangential + np.outer(
            self._tangential @ direction, kt_y
        )
        normal = (kn_y @ direction) * self._vertical + np.outer(self._vertical @ direction, kn_y)
        trial = self.laws["normal"].jacobian
        limit = (mu_y @ direction) * trial + mu * normal + np.outer(trial @ direction, mu_y)
        if kt == 0.0:
            limit = np.zeros_like(limit)
        return {
            "normal": normal,
            "elastic": elastic,
            "negative": -limit,
            "positive": limit,
            "lower": -elastic - limit,
            "upper": -elastic + limit,
        }

    def _edge(self, phase, jacobian):
        b = basis(phase.value % tau, self.nh)
        return np.outer(self._weights * b, b @ jacobian)

    def _panel_force(self, panel, moment):
        """Slip follows ±μN on its own interval. 粘着时保留切向历史偏置。"""
        if self.shape[-1] == 1 or panel.law == "elastic":
            offset = 0.0 if panel.offset is None else panel.offset.value
            return moment @ (self.laws[panel.law].coefficients + offset * self.dc)
        kt, kn, preload, mu = self.parameter_values
        normal = normal_moment(
            moment,
            self.laws["normal"].coefficients,
            panel.left.value,
            panel.right.value,
            self.pairs[:, :, 1],
            stiffness=kn,
            preload=preload,
        )
        if panel.law == "normal":
            return normal
        sign = 1 if panel.law == "positive" else -1
        return sign * (mu if kt else 0.0) * normal

    def _add_tangent(self, target, moment, panel, grad):
        """Accumulate W B_y + W[:,0] c_y in quadratic work.

        位移导数只是选取切向或法向列并缩放。仅参数列需要一般矩阵乘法。
        The stick offset is a rank-one term and can depend on every input.
        """
        width, n = self.shape[-1], self.pairs.size
        kt, kn, _, mu = self.parameter_values[:4]
        if panel.law == "elastic":
            # Neither DC tangential displacement nor sin(0θ) creates shear.
            target[:, 2 * width : n : width] += kt * moment[:, 2 : 2 * self.shape[0]]
            target += np.outer(moment[:, 0], grad)
        elif width == 2:
            scale = kn
            if panel.law != "normal":
                scale *= (mu if kt else 0.0) * (1 if panel.law == "positive" else -1)
            target[:, 1:n:2] += scale * moment
        target[:, n:] += moment @ self.laws[panel.law].jacobian[:, n:]

    def _project(self, direction=None):
        derivatives = _FrictionDerivatives(self, direction)
        rows = 2 * self.shape[0]
        width = self.shape[-1]
        force = np.zeros((rows, width))
        jacobian = np.zeros((rows, width, self.zero.size))
        for coordinate, blocks in enumerate(self._blocks):
            for panel, moment in blocks:
                law = self.laws[panel.law]
                if not self.zero.size:
                    force[:, coordinate] += self._panel_force(panel, moment)
                    continue
                grad, change = derivatives.offset(panel.offset)
                if direction is None:
                    # 相邻分段的力连续，一阶积分端点项抵消。
                    # Continuity of traction cancels the first-order endpoint terms.
                    force[:, coordinate] += self._panel_force(panel, moment)[:rows]
                    self._add_tangent(jacobian[:, coordinate], moment[:rows], panel, grad)
                else:
                    coefficients = law.jacobian + np.outer(self.dc, grad)
                    # 一阶切线可能跳变，D_v J 需加上下端点的 Leibniz 项。
                    # D_v J includes +h(b) f_y(b) D_v b - h(a) f_y(a) D_v a for each panel.
                    # h(θ) is the weighted Fourier test basis.
                    tangent = moment @ (derivatives.changes[panel.law] + np.outer(self.dc, change))
                    left = derivatives.phase(panel.left)[0] @ direction
                    right = derivatives.phase(panel.right)[0] @ direction
                    tangent += right * self._edge(panel.right, coefficients)
                    tangent -= left * self._edge(panel.left, coefficients)
                    jacobian[:, coordinate, :] += tangent[:rows]
        if direction is None and self.parameter_values[3] == 0:
            # 固定 μ=0 时切向力恒为零。Keep the one-sided μ column for sliding.
            force[:, 0] = 0.0
            jacobian[:, 0, : self.pairs.size] = 0.0
        if direction is None and width == 2 and self.parameter_values[2] > 0.0:
            if self._whole:
                # Do not lose the small DC increment in (P + k y₀) − P.
                force[0, 1] = self.parameter_values[1] * self.pairs[0, 0, 1]
            else:
                force[0, 1] -= self.parameter_values[2]
            jacobian[0, 1, :] -= self._parameter_jac[2]
        return force.reshape(self.shape), jacobian.reshape(self.pairs.size, self.zero.size)

    def product(self, direction):
        """Apply the coupled force tangent to a displacement direction, holding parameters fixed.

        仅构造一个方向的系数变化。重用事件时刻、粘着偏置导数和区间投影。
        """
        v = np.asarray(direction, dtype=float)
        if self.shape[-1] != 2 or v.shape != self.shape or not np.isfinite(v).all():
            raise ValueError("Expected a finite coupled displacement direction (H+1, 2, 2)")
        kt, kn, _, mu = self.parameter_values
        dx, dy = _motions(v)
        normal, elastic = kn * dy, kt * dx
        limit = (mu if kt else 0.0) * normal
        columns = dict(
            normal=normal,
            elastic=elastic,
            positive=limit,
            negative=-limit,
            lower=-elastic - limit,
            upper=-elastic + limit,
        )
        # A single column uses the same chain rule as the full tangent.
        trial = copy(self)
        trial.zero = np.zeros(1)
        trial.laws = {
            name: _Series(law.coefficients, columns[name][:, None])
            for name, law in self.laws.items()
        }
        derivatives = _FrictionDerivatives(trial)
        result = np.zeros((2 * self.nh, 2))
        for axis, blocks in enumerate(self._blocks):
            if axis == 0 and mu == 0:
                continue
            for panel, moment in blocks:
                grad, _ = derivatives.offset(panel.offset)
                result[:, axis] += moment @ (columns[panel.law] + grad[0] * self.dc)
        return result.reshape(self.shape)

    def directional(self, direction):
        """Return the derivative of the force Jacobian along a coefficient/parameter direction."""
        if not self.zero.size:
            raise ValueError("Second derivatives require a full tangent")
        direction = np.asarray(direction, dtype=float)
        if direction.shape != self.zero.shape or not np.isfinite(direction).all():
            raise ValueError(
                "provide one finite direction entry per coefficient and force parameter"
            )
        if (
            self.shape[-1] == 2
            and self.parameter_values[2] == 0.0
            and self._parameter_jac[2] @ direction != 0.0
        ):
            raise ValueError("normal preload subtraction has no second derivative at n0=0")
        return self._project(direction)[1]


def _motions(pairs):
    """Only relative tangential motion matters. Keep the normal mean."""
    x, y = pairs.reshape(-1, 2).T.copy()
    x[:2], y[1] = 0.0, 0.0
    return x, y


def prepare(force, pairs, samples, *, matrix_free=False):
    """Project one Jenkins contact. matrix_free supplies product(v) instead of tangent columns."""
    if force.integration != "event":
        raise ValueError("analytic friction requires continuous event integration")
    pairs = np.asarray(pairs, dtype=float)
    width = 1 if force.a0 is not None else 2
    if pairs.ndim != 3 or pairs.shape[1:] != (2, width) or not len(pairs):
        raise ValueError("friction coefficients must have shape (Nh, 2, active DOFs)")
    if not np.isfinite(pairs).all():
        raise ValueError("friction coefficients must be finite")
    if matrix_free and width != 2:
        raise ValueError("Matrix-free projection requires coupled normal and tangential motion")
    return _FrictionProjection(force, pairs, matrix_free)


def state_durations(projection):
    """Intervals (state, Δθ, gradient) in cyclic order for a two-axis Jenkins contact.

    Gradient columns follow [q, kx, ky, n0, mu]. A release from slip has
    a moving endpoint even though its boundary term cancels in the force
    projection. Its defining equation is the extremum of the slip bound.
    粘着跨越零相位时合并首尾两段，避免把相位零点误认为滑块复位。
    """
    if not projection.zero.size:
        raise ValueError("Duration derivatives require a full tangent")
    if len(projection._blocks) != 2:
        raise ValueError("requires coupled normal and tangential motion")
    shear, normal = projection._blocks
    phase = _FrictionDerivatives(projection, projection.zero).phase
    intervals = []
    for index, (group, _) in enumerate(normal):
        panels = [s for s, _ in shear if group.left.value <= s.left.value < group.right.value]
        edges = []
        for p in panels:
            start = p.left
            if p.law == "elastic" and start.guard is None and start.value != 0:
                # ∂θ(±μ N − kx x) = 0 at the transition from slip to stick.
                start = p.offset.samples[0][2]
                if start.order != 1 or abs(start.value - p.left.value) > 1e-9:
                    raise ValueError("degenerate slip release")
            edges.append(phase(start)[0])
        # 零相位入滑时，末端也随同一事件移动。The normal panel alone has a fixed cut.
        edges.append(phase(panels[-1].right)[0])
        # 若正好在相位零点释放，区间首尾是同一个移动的极值点。
        # A release at the phase cut moves both copies of the same event.
        if group.left.guard is None and panels[0].law == "elastic" and panels[-1].law != "elastic":
            start = panels[0].offset.samples[0][2]
            if start.order != 1 or abs(start.value - tau) > 1e-9:
                raise ValueError("degenerate slip release at the period boundary")
            edges[0] = edges[-1] = phase(start)[0]
        for i, panel in enumerate(panels):
            intervals.append(
                (panel.law, panel.right.value - panel.left.value, edges[i + 1] - edges[i])
            )
        next_group = normal[(index + 1) % len(normal)][0]
        opening = next_group.left.value - group.right.value
        if index == len(normal) - 1:
            opening += tau
        if opening > 1e-12:
            intervals.append(("open", opening, phase(next_group.left)[0] - phase(group.right)[0]))
    if not intervals:
        return [("open", tau, projection.zero.copy())]
    if len(intervals) > 1 and intervals[0][0] == intervals[-1][0]:
        name, length, gradient = intervals.pop()
        intervals[0] = (name, length + intervals[0][1], gradient + intervals[0][2])
    return intervals
