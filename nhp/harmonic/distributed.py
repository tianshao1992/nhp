"""双切向接触的矩阵自由线性化 / Three-coordinate distributed Jenkins balance."""

from dataclasses import dataclass, replace
from itertools import chain
from math import frexp, fsum, ldexp

import numpy as np
from scipy.linalg import norm
from scipy.sparse.linalg import LinearOperator, gmres

from .._roundoff import _product
from ..forces.jenkins import ClosureError
from ..forces.jenkins import project as replay
from ..forces.jenkins_reference import ReferenceError
from ..forces.jenkins_tangent import TangentError, preload_derivative, project, project_and_tangent
from .jenkins import Orbit, _anderson, _seed, _stiffness, _system, pairs, phasors


def rotate(q, angle):
    """Fourier coefficients of q(θ+angle). DC stays fixed."""
    h = np.arange(1, (q.shape[-1] + 1) // 2)
    z = (q[..., 1::2] - 1j * q[..., 2::2]) * np.exp(1j * h * angle)
    out = np.empty(q.shape)
    out[..., 0], out[..., 1::2], out[..., 2::2] = q[..., 0], z.real, -z.imag
    return out


def _rate(q):
    h = np.arange(1, (q.shape[-1] + 1) // 2)
    out = np.zeros_like(q)
    out[..., 1::2], out[..., 2::2] = h * q[..., 2::2], -h * q[..., 1::2]
    return out


def _offsets(offset, area, law):
    """局部名义预载 / Validate before changing the reference for normal DC."""
    if offset is None:
        return None
    if np.shape(offset) != np.shape(area) or np.iscomplexobj(offset):
        raise ValueError("Expected one real preload offset per contact point")
    values = np.array(offset, dtype=float, copy=True)
    local = law.preload + values
    if not np.isfinite(local).all() or np.any(local < 0):
        raise ValueError("Point preloads must be finite and nonnegative")
    values.setflags(write=False)
    return values


def _project_at_load(evaluate, x, law, offset, **options):
    """Project a fresh, rotated k*q. Combine static loads before adding motion."""
    if offset is None:
        return evaluate(x, law, **options)
    local = law.preload + offset
    if options.get("fallback") is not None:
        # A finite difference must perturb the small increment, never a large
        # absolute preload. Only the explicit FD option needs scalar-law batches.
        order = np.argsort(local, kind="stable")
        cuts = np.flatnonzero(np.diff(local[order])) + 1
        batches = []
        for rows in np.split(order, cuts):
            point_law = replace(law, preload=local[rows[0]])
            batches.append(evaluate(x[rows], point_law, **options))
        restore = np.argsort(order)
        return tuple(np.concatenate(parts)[restore] for parts in zip(*batches, strict=True))
    dc = x[:, 0, 0].copy()
    x[:, 0, 0] += local
    result = evaluate(x, replace(law, preload=0.0), **options)
    force, opened = result[:2]
    force[:, 0, 0] = np.where(opened == 0, dc, force[:, 0, 0] - local)
    return result


def _phase_inputs(q, area):
    if np.iscomplexobj(q) or np.iscomplexobj(area):
        raise ValueError("Phase alignment requires real coefficients and area fractions")
    return np.asarray(q, dtype=float), np.asarray(area, dtype=float)


class _PhaseLockError(ArithmeticError):
    """The reference harmonic is too small to define the sampling phase."""


@dataclass(frozen=True)
class PhaseGrid:
    """采样相位 / Align the grid with the area's first harmonic along one axis.

    With axis=None use a prescribed time shift. offset is in radians.
    The forcing, displacements and returned reactions stay in the original frame.
    """

    axis: int | None = None
    offset: float = 0.0

    def __post_init__(self):
        if self.axis is not None and (type(self.axis) is not int or not 0 <= self.axis <= 2):
            raise ValueError("Use axis None, 0, 1 or 2")
        if not np.isrealobj(self.offset) or not np.isfinite(self.offset):
            raise ValueError("Use axis None, 0, 1 or 2 and a finite phase")

    def phase(self, q, area):
        if self.axis is None:
            return self.offset, None
        q, area = _phase_inputs(q, area)
        ref = q[:, self.axis, 1:3]
        a, b = area @ ref
        peak = np.max(abs(q))
        amplitude = np.hypot(a, b)
        if amplitude <= 1e-4 * peak and peak > 0:
            # A near cancellation can move the angle or even flip the lock
            # decision. Scale by a power of two before splitting products.
            exponent = frexp(peak)[1]
            high, low = _product(area[:, None], np.ldexp(ref, -exponent))
            a, b = (ldexp(fsum(chain(x, y)), exponent) for x, y in zip(high.T, low.T, strict=True))
            amplitude = np.hypot(a, b)
        if amplitude <= 1e-12 * peak:
            raise _PhaseLockError("Cannot lock a vanishing first harmonic")
        grad = np.zeros(q.shape)
        direction = np.array([-b, a]) / amplitude
        grad[:, self.axis, 1:3] = area[:, None] * direction / amplitude
        return self.offset + np.arctan2(b, a), grad

    def reaction(self, q, area, law, *, preload_offset=None):
        q, area = _phase_inputs(q, area)
        preload_offset = _offsets(preload_offset, area, law)
        angle, _ = self.phase(q, area)
        trial = rotate(q, angle) * _stiffness(law)
        f = _project_at_load(replay, trial, law, preload_offset)[0]
        return phasors(area[:, None, None] * rotate(f, -angle))


def _snapshot(values):
    """Borrow immutable storage across modes, never a caller's reusable work array."""
    # A read-only NumPy owner may still have writable views created earlier.
    if isinstance(values.base, bytes):
        return values
    return np.ndarray(values.shape, dtype=values.dtype, buffer=values.tobytes())


def _transfer(g, v):
    y = phasors(v).reshape(g.shape[:2])
    return pairs((g @ y[..., None])[..., 0])


def _parameter_columns(g, inputs):
    return {k: _transfer(g, v) for k, v in inputs.items()}


class _ParameterColumns:
    """Keep the dataclass field and its dict API while deferring G F_p until first use."""

    def __get__(self, state, owner=None):
        if state is None:
            raise AttributeError("partials")  # Required field, no dataclass default.
        if callable(state._columns):
            state._columns = state._columns()
        return state._columns

    def __set__(self, state, value):
        state._columns = value


@dataclass
class Linearization:
    """Harmonic residual, its Jacobian and fixed-q partials (µm per unit)."""

    residual: np.ndarray
    jacobian: LinearOperator
    partials: dict[str, np.ndarray] = _ParameterColumns()
    orbit: Orbit
    force_jacobian: LinearOperator
    force_partials: dict[str, np.ndarray]

    @property
    def reaction(self):
        return self.orbit.reaction

    def contributions(self, z):
        """Local parameter gradients per point for z=Gᵀψ in real Fourier coordinates.

        Contact changes are independent at fixed q. The sum over points gives
        the derivative for one uniform parameter. Area is already included.
        """
        if np.shape(z) != self.residual.shape or np.iscomplexobj(z) or not np.isfinite(z).all():
            raise ValueError("Expected a finite real dual with the displacement shape")
        return {name: -np.einsum("ijk,ijk->i", z, r) for name, r in self.force_partials.items()}

    def solve(self, rhs, *, transpose=False, rtol=1e-10):
        """解 J v = rhs 或 Jᵀ v = rhs。No branch switching or regularization."""
        if (
            np.shape(rhs) != self.residual.shape
            or np.iscomplexobj(rhs)
            or not np.isfinite(rhs).all()
            or not 0 < rtol < 1
        ):
            raise ValueError("Use finite real right-hand side shaped like q and 0 < rtol < 1")
        op = self.jacobian.T if transpose else self.jacobian
        # BLAS nrm2 on a flat vector avoids overflow/underflow in b @ b.
        b = np.asarray(rhs, dtype=float).ravel()
        scale = norm(b)
        if scale == 0:
            return np.zeros_like(self.residual)
        if not np.isfinite(scale) or scale < np.finfo(float).tiny:
            raise ValueError("Rescale the right-hand side")
        x, status = gmres(op, b / scale, rtol=rtol, restart=32, maxiter=6)
        x = x * scale
        if (
            status
            or not np.isfinite(x).all()
            or not norm(op @ x - b, check_finite=False) / scale <= 2 * rtol
        ):
            raise ArithmeticError("Unresolved Jenkins tangent solve")
        return x.reshape(self.residual.shape)


class JenkinsBalance:
    """q + G F(q) = free, real arrays (points, 3, 1+2H), no DC sine.

    g[h] and free[h] use a−ib phasors and real DC. Areas multiply the
    contact forces once. All derivatives act on the physical displacement.
    Optional preload_offset[j] adds to the reference preload before area
    weighting. The static reaction is balanced separately at each point.
    The model snapshots g, free and area. Construct a new balance for changed inputs.
    """

    _backend = None

    def __init__(
        self, g, free, area, law, *, grid=PhaseGrid(), preload_offset=None, fast_windows=False
    ):
        if not isinstance(fast_windows, bool):
            raise ValueError("Use a boolean fast_windows option")
        self.fast_windows = fast_windows
        g, free, area = _system(g, free, area)
        self._g, self.free, self.area = _snapshot(g), _snapshot(free), _snapshot(area)
        self.law, self.grid = law, grid
        self.shape = len(self.area), 3, 2 * len(self.free) - 1
        self.k = _stiffness(law)
        self.preload_offset = _offsets(preload_offset, self.area, law)

    @property
    def g(self):
        """Fixed receptance shared by the residual, tangent and deferred derivatives."""
        return self._g

    def _coefficients(self, q):
        if np.shape(q) != self.shape or np.iscomplexobj(q) or not np.isfinite(q).all():
            raise ValueError("Expected real coefficients (points,3,1+2H)")
        # Promote before multiplying harmonics in _rate. Integer overflow
        # and single-precision rounding can be amplified by the phase gradient.
        return np.asarray(q, dtype=float)

    def scaled(self, q):
        """力单位的试算系数 / Include point preload offsets only in the normal DC."""
        trial = self.k * self._coefficients(q)
        if self.preload_offset is not None:
            trial[:, 0, 0] += self.preload_offset
        return trial

    def _reaction(self, f, angle):
        return self.area[:, None, None] * rotate(f, -angle)

    def _project(self, evaluate, aligned, **options):
        return _project_at_load(
            evaluate,
            aligned,
            self.law,
            self.preload_offset,
            backend=self._backend,
            fast_windows=self.fast_windows,
            **options,
        )

    def reaction_dual(self, v):
        """Gᴴ v = conj(Gᵀ conj(v)). Avoid keeping another dense copy of G."""
        if np.shape(v) != self.shape or np.iscomplexobj(v) or not np.isfinite(v).all():
            raise ValueError("Expected a real adjoint with the displacement shape")
        z = phasors(v).reshape(self.free.shape)
        y = (self.g.transpose(0, 2, 1) @ z.conj()[..., None])[..., 0].conj()
        return pairs(y)

    def orbit(self, q, iterations=0):
        q = self._coefficients(q)
        x = self.k * q
        angle, _ = self.grid.phase(q, self.area)
        f, opened, slipped, defect = self._project(project, rotate(x, angle))
        force = self._reaction(f, angle)
        return Orbit(
            phasors(q), phasors(force), opened, slipped, defect, iterations, self.preload_offset
        )

    def residual(self, q):
        force = self.orbit(q).reaction.reshape(self.free.shape)
        return self._compatibility(q, force)

    def _compatibility(self, q, force):
        # TwoSum recovers the rounding of the subtraction. Add that part
        # after cancellation with q, identically for replay and Newton.
        motion = (self.g @ force[..., None])[..., 0]
        high = motion - self.free
        part = high - motion
        low = (motion - (high - part)) - (self.free + part)
        return (q + pairs(high)) + pairs(low)

    def mixed_step(self, q, *, displacement_tol=1e-9, force_tol=1e-8):
        """同时校正位移与力 / One mixed Newton step near a regular solution.

        Return (orbit, force_defect). Keep F + D Δq for transfer to the structure
        and independently replay F(q + Δq) to check the local force law. Supply
        tolerances in the displacement and area-weighted force units of the model.
        A fold needs a bordered solve. A small defect cannot certify time resolution.
        """
        if not (0 < displacement_tol < np.inf and 0 < force_tol < np.inf):
            raise ValueError("Expected positive displacement and force tolerances")
        lin = self.linearize(q)
        dq = -lin.solve(lin.residual)
        if not np.max(abs(dq)) <= displacement_tol:
            raise ArithmeticError("Mixed step requires a nearby equilibrium")
        updated = q + dq
        change = (lin.force_jacobian @ dq.ravel()).reshape(q.shape)
        force = lin.reaction + phasors(change)
        replay = self.orbit(updated, iterations=1)
        defect = float(np.max(abs(force - replay.reaction)))
        error = self._compatibility(updated, force.reshape(self.free.shape))
        jump = float(np.max(abs(error)))
        if not (defect <= force_tol and jump <= displacement_tol):
            raise ArithmeticError(
                f"Mixed replay failed (force defect {defect:.3g}, displacement defect {jump:.3g})"
            )
        return replace(replay, reaction=force), defect

    def solve(self, *, initial=None, mix=1.0):
        """Reuse the original Anderson iterations with an optional moving phase grid."""
        if not 0 < mix <= 1:
            raise ValueError("Require 0 < mix <= 1")
        q = _seed(self.g, self.free, self.area, self.k, initial)
        q, it = _anderson(lambda z: -self.residual(z), q, mix)
        return self.orbit(q, it)

    def newton(self, initial=None, *, tol=1e-10, limit=16, fallback=None, with_tangent=False):
        """从给定相量或全粘预测校正 / Damped Newton, no automatic reseeding.

        Optional fallback (N) applies only to trial corrections. Re-linearize
        the accepted orbit independently before using its sensitivities.
        With with_tangent=True, require regular histories at every iterate
        and return (orbit, linearization), reusing the last integration.
        """
        if not 0 < tol < np.inf or type(limit) is not int or limit < 0:
            raise ValueError("Need positive tolerance and a nonnegative limit")
        q = _seed(self.g, self.free, self.area, self.k, initial)
        if with_tangent and fallback is not None:
            raise ValueError("An accepted tangent requires an analytic solve")
        lin = self.linearize(q) if with_tangent else None
        r = lin.residual if with_tangent else self.residual(q)
        for step in range(limit + 1):
            if np.max(abs(r)) <= tol:
                if with_tangent:
                    lin.orbit.iterations = step
                    return lin.orbit, lin
                return self.orbit(q, step)
            if step == limit:
                break
            if not with_tangent:
                lin = self.linearize(q, fallback=fallback)
            change = lin.solve(r)
            size = norm(r.ravel(), check_finite=False)
            for j in range(9):
                scale = 0.5**j
                trial = q - scale * change
                try:
                    if with_tangent:
                        candidate = self.linearize(trial)
                        err = candidate.residual
                    else:
                        err = self.residual(trial)
                except (ClosureError, ReferenceError, TangentError, _PhaseLockError):
                    continue
                if norm(err.ravel(), check_finite=False) < (1 - 1e-4 * scale) * size:
                    q, r = trial, err
                    if with_tangent:
                        lin = candidate
                    break
            else:
                raise ArithmeticError("No decreasing Newton step with closed slider histories")
        raise ArithmeticError(f"Newton residual {np.max(abs(r)):.3g} exceeds {tol:g}")

    def jacobian(self, q, *, blocks=None):
        """Blocks supplied by the caller must be evaluated on the sampling grid."""
        return self.linearize(q, blocks=blocks).jacobian

    def linearize(self, q, *, blocks=None, fallback=None):
        """J=I+G D. Include the rank-one phase change and its transpose."""
        q = self._coefficients(q)
        x = self.k * q
        angle, grad = self.grid.phase(q, self.area)
        aligned = rotate(x, angle)
        internal_tangent = blocks is None and fallback is None
        if blocks is None:
            f, opened, slipped, defect, blocks = self._project(
                project_and_tangent, aligned, fallback=fallback
            )
        else:
            f, opened, slipped, defect = self._project(project, aligned)
        p, _, width = self.shape
        if (
            np.shape(blocks) != (p, 3 * width, 3 * width)
            or np.iscomplexobj(blocks)
            or not np.isfinite(blocks).all()
        ):
            raise ValueError("Expected one finite real square tangent block per point")
        area = self.area[:, None, None]
        local = area * blocks * np.repeat(self.k, width)
        force = self._reaction(f, angle)

        def apply(a, v):
            z = rotate(v.reshape(self.shape), angle)
            change = (a @ z.reshape(p, -1, 1)).reshape(self.shape)
            return rotate(change, -angle)

        # δ′(q) rotates both the input displacement and output force.
        correction = None
        if grad is not None:
            correction = apply(local, _rate(q)) - _rate(force)
            if internal_tangent:
                # A closed normal spring commutes with phase rotation. Even
                # float64 subtraction here can swamp a tiny reference harmonic.
                # Retain the sampled shear terms and any caller-supplied blocks.
                correction[opened == 0, 0] = 0.0

        def forward(v):
            change = apply(local, v)
            if grad is not None:
                change += correction * np.vdot(grad, v)
            return change.ravel()

        def backward(z):
            change = apply(local.transpose(0, 2, 1), z)
            if grad is not None:
                change += grad * np.vdot(correction, z)
            return change.ravel()

        def product(v):
            return v.ravel() + _transfer(self.g, forward(v).reshape(self.shape)).ravel()

        def adjoint(v):
            return v.ravel() + backward(self.reaction_dual(v.reshape(self.shape)))

        # Fixed-q parameters do not change the sampling phase. Tangential
        # force scales as μ T(E/μ, N, 1) on each smooth branch.
        normal = q.copy()
        normal[:, 1:] = 0
        shear = apply(local, q - normal)
        changes = dict(
            preload=area * rotate(preload_derivative(blocks), -angle),
            kn=apply(local, normal) / self.law.kn,
            kt=shear / self.law.kt,
        )
        if self.law.mu > 0:
            friction = force - shear
            friction[:, 0] = 0
            changes["mu"] = friction / self.law.mu
        # The public force_partials remain writable. Retain independent inputs for
        # the first read of partials, without copying G per linearization.
        inputs = {k: v.copy() for k, v in changes.items()}
        g = self.g

        def partials():
            return _parameter_columns(g, inputs)

        op = LinearOperator((q.size, q.size), matvec=product, rmatvec=adjoint, dtype=float)
        derivative = LinearOperator(op.shape, matvec=forward, rmatvec=backward, dtype=float)
        orbit = Orbit(phasors(q), phasors(force), opened, slipped, defect, 0, self.preload_offset)
        residual = self._compatibility(q, orbit.reaction.reshape(self.free.shape))
        state = Linearization(residual, op, partials, orbit, derivative, changes)
        return self._prepare(state, local, angle, grad, correction)

    def _prepare(self, state, local, angle, grad, correction):
        """Extension point for device solvers. CPU operators close over these same blocks."""
        return state
