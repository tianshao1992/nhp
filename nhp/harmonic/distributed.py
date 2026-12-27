"""双切向接触的矩阵自由线性化 / Three-coordinate distributed Jenkins balance."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import norm
from scipy.sparse.linalg import LinearOperator, gmres

from ..forces.jenkins import ClosureError
from ..forces.jenkins import project as replay
from ..forces.jenkins_tangent import preload_derivative, project, project_and_tangent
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
        a, b = area @ q[:, self.axis, 1:3]
        amplitude = np.hypot(a, b)
        if amplitude <= 1e-12 * np.max(abs(q)):
            raise ArithmeticError("Cannot lock a vanishing first harmonic")
        grad = np.zeros(q.shape)
        grad[:, self.axis, 1:3] = area[:, None] * np.array([-b, a]) / amplitude**2
        return self.offset + np.arctan2(b, a), grad

    def reaction(self, q, area, law):
        angle, _ = self.phase(q, area)
        f = replay(rotate(q, angle) * _stiffness(law), law)[0]
        return phasors(area[:, None, None] * rotate(f, -angle))


@dataclass
class Linearization:
    """Harmonic residual, its Jacobian and fixed-q partials (µm per unit)."""

    residual: np.ndarray
    jacobian: LinearOperator
    partials: dict[str, np.ndarray]
    reaction: np.ndarray
    force_jacobian: LinearOperator
    force_partials: dict[str, np.ndarray]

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
    """

    _backend = None

    def __init__(self, g, free, area, law, *, grid=PhaseGrid(), fast_windows=False):
        if not isinstance(fast_windows, bool):
            raise ValueError("Use a boolean fast_windows option")
        self.fast_windows = fast_windows
        self.g, self.free, self.area = _system(g, free, area)
        self.law, self.grid = law, grid
        self.shape = len(self.area), 3, 2 * len(self.free) - 1
        self.k = _stiffness(law)

    def scaled(self, q):
        if np.shape(q) != self.shape or np.iscomplexobj(q) or not np.isfinite(q).all():
            raise ValueError("Expected real coefficients (points,3,1+2H)")
        return self.k * q

    def orbit(self, q, iterations=0):
        x = self.scaled(q)
        angle, _ = self.grid.phase(q, self.area)
        f, opened, slipped, defect = project(
            rotate(x, angle), self.law, backend=self._backend, fast_windows=self.fast_windows
        )
        force = self.area[:, None, None] * rotate(f, -angle)
        return Orbit(phasors(q), phasors(force), opened, slipped, defect, iterations)

    def residual(self, q):
        force = self.orbit(q).reaction.reshape(self.free.shape)
        return q + pairs((self.g @ force[..., None])[..., 0] - self.free)

    def solve(self, *, initial=None, mix=1.0):
        """Reuse the original Anderson iterations with an optional moving phase grid."""
        if not 0 < mix <= 1:
            raise ValueError("Require 0 < mix <= 1")
        q = _seed(self.g, self.free, self.area, self.k, initial)
        q, it = _anderson(lambda z: -self.residual(z), q, mix)
        return self.orbit(q, it)

    def newton(self, initial=None, *, tol=1e-10, limit=16, fallback=None):
        """从给定相量或全粘预测校正 / Damped Newton, no automatic reseeding.

        Optional fallback (N) applies only to trial corrections. Re-linearize
        the accepted orbit independently before using its sensitivities.
        """
        if not 0 < tol < np.inf or type(limit) is not int or limit < 0:
            raise ValueError("Need positive tolerance and a nonnegative limit")
        q = _seed(self.g, self.free, self.area, self.k, initial)
        r = self.residual(q)
        for step in range(limit + 1):
            if np.max(abs(r)) <= tol:
                return self.orbit(q, step)
            if step == limit:
                break
            change = self.linearize(q, fallback=fallback).solve(r)
            norm = np.linalg.norm(r)
            for j in range(9):
                scale = 0.5**j
                trial = q - scale * change
                try:
                    err = self.residual(trial)
                except ClosureError:
                    continue
                if np.linalg.norm(err) < (1 - 1e-4 * scale) * norm:
                    q, r = trial, err
                    break
            else:
                raise ArithmeticError("No decreasing Newton step with closed slider histories")
        raise ArithmeticError(f"Newton residual {np.max(abs(r)):.3g} exceeds {tol:g}")

    def jacobian(self, q, *, blocks=None):
        """Blocks supplied by the caller must be evaluated on the sampling grid."""
        return self.linearize(q, blocks=blocks).jacobian

    def linearize(self, q, *, blocks=None, fallback=None):
        """J=I+G D. Include the rank-one phase change and its transpose."""
        x = self.scaled(q)
        angle, grad = self.grid.phase(q, self.area)
        aligned = rotate(x, angle)
        if blocks is None:
            f, *_, blocks = project_and_tangent(
                aligned,
                self.law,
                fallback=fallback,
                backend=self._backend,
                fast_windows=self.fast_windows,
            )
        else:
            f = project(aligned, self.law, backend=self._backend, fast_windows=self.fast_windows)[0]
        p, _, width = self.shape
        if (
            np.shape(blocks) != (p, 3 * width, 3 * width)
            or np.iscomplexobj(blocks)
            or not np.isfinite(blocks).all()
        ):
            raise ValueError("Expected one finite real square tangent block per point")
        area = self.area[:, None, None]
        local = area * blocks * np.repeat(self.k, width)
        force = area * rotate(f, -angle)

        def apply(a, v):
            z = rotate(v.reshape(self.shape), angle)
            change = (a @ z.reshape(p, -1, 1)).reshape(self.shape)
            return rotate(change, -angle)

        def transfer(a, v):
            y = phasors(v).reshape(self.free.shape)
            return pairs((a @ y[..., None])[..., 0])

        # δ′(q) rotates both the input displacement and output force.
        correction = None
        if grad is not None:
            correction = apply(local, _rate(q)) - _rate(force)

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
            return v.ravel() + transfer(self.g, forward(v).reshape(self.shape)).ravel()

        def adjoint(v):
            # Gᴴ y = conj(Gᵀ conj(y)). Avoid keeping another dense copy of G.
            z = phasors(v.reshape(self.shape)).reshape(self.free.shape)
            y = (self.g.transpose(0, 2, 1) @ z.conj()[..., None])[..., 0].conj()
            return v.ravel() + backward(pairs(y))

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
        partials = {k: transfer(self.g, v) for k, v in changes.items()}
        op = LinearOperator((q.size, q.size), matvec=product, rmatvec=adjoint, dtype=float)
        residual = q + transfer(self.g, force) - pairs(self.free)
        derivative = LinearOperator(op.shape, matvec=forward, rmatvec=backward, dtype=float)
        state = Linearization(residual, op, partials, phasors(force), derivative, changes)
        return self._prepare(state, local, angle, grad, correction)

    def _prepare(self, state, local, angle, grad, correction):
        """Extension point for device solvers. CPU operators close over these same blocks."""
        return state
