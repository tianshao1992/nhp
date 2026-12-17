"""Explicit derivatives for displacement forces evaluated on the AFT grid."""

from functools import cached_property, partial

import numpy as np

from .fourier import sampled_basis


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _samples(value, displacement):
    return np.broadcast_to(_array(value).copy(), displacement.T.shape).T


class _SampledProjection:
    """用相同的 Fourier 基重构与投影。Use X → B X → f → P f."""

    def __init__(self, kernel, force, pairs, samples, *, displacement):
        nh, _, width = pairs.shape
        self._shape = (2 * nh, width)
        self._size = pairs.size
        self._basis, self._project = sampled_basis(nh, samples)
        self._law = kernel(force, _array(displacement).T)
        self._columns = [
            i for i, name in enumerate(kernel.names) if _array(force.getfrom(name)).size == 1
        ]
        self.parameters = tuple(kernel.names[i] for i in self._columns)
        self.force = (self._project @ self._law.force).reshape(pairs.shape)

    def _assemble(self, partial_x, partial_p):
        # J_{bi,aj} = Σ_t P_{bt} (∂f_i/∂x_j)_t B_{ta}.
        # i,j are DOFs, a,b are Fourier slots, and t indexes the common samples.
        tangent = np.einsum(
            "bt,tij,ta->biaj", self._project, partial_x, self._basis, optimize=True
        ).reshape(self._size, self._size)
        if not self.parameters:
            return tangent
        partials = np.einsum(
            "bt,tip->bip", self._project, partial_p[..., self._columns], optimize=True
        ).reshape(self._size, -1)
        return np.concatenate((tangent, partials), axis=1)

    @cached_property
    def jacobian(self):
        return self._assemble(*self._law.jacobian())

    def directional(self, direction):
        direction = np.asarray(direction, dtype=np.float64).reshape(
            self._size + len(self.parameters)
        )
        dx = self._basis @ direction[: self._size].reshape(self._shape)
        dp = np.zeros(len(self._law.names))
        dp[self._columns] = direction[self._size :]
        return self._assemble(*self._law.directional(dx, dp))


class _DoubleGap:
    names = ("k", "g")

    def __init__(self, force, x):
        k, gap = _samples(force.k, x), _samples(force.g, x)
        positive, negative = x - gap, -x - gap
        plus, minus = (positive > 0).astype(float), (negative > 0).astype(float)
        self._stiffness = k
        self._active = plus + minus
        self._gap_factor = minus - plus
        self._profile = np.maximum(positive, 0.0) - np.maximum(negative, 0.0)
        self._identity = np.eye(x.shape[-1])
        self.force = k * self._profile

    def jacobian(self):
        # 在固定接触状态内求导。The ReLU derivative is zero at a just-touching sample.
        tangent = (self._stiffness * self._active)[..., None] * self._identity
        return tangent, np.stack((self._profile, self._stiffness * self._gap_factor), axis=-1)

    def directional(self, dx, dp):
        dk, dg = dp
        tangent = (dk * self._active)[..., None] * self._identity
        d_profile = self._active * dx + self._gap_factor * dg
        return tangent, np.stack((d_profile, dk * self._gap_factor), axis=-1)


class _CoupledCubic:
    names = ("k",)
    _relative_map = np.array(((1.0, -1.0), (-1.0, 1.0)))

    def __init__(self, force, x):
        self._relative = x @ self._relative_map.T
        self._stiffness = _array(force.k).copy().reshape(-1)
        self.force = self._stiffness * self._relative**3

    def jacobian(self):
        # Δ = B_rel x,  ∂f/∂x = diag(3kᵢ Δᵢ²) B_rel.
        relative = self._relative
        tangent = (3.0 * self._stiffness * relative**2)[..., None] * self._relative_map
        return tangent, (relative**3)[..., None]

    def directional(self, dx, dp):
        relative = self._relative
        d_relative = dx @ self._relative_map.T
        factor = 6.0 * self._stiffness * relative * d_relative + 3.0 * dp[0] * relative**2
        return factor[..., None] * self._relative_map, (3.0 * relative**2 * d_relative)[..., None]


class _Rub:
    names = ("k", "g", "miu")
    _rotation = np.array(((0.0, -1.0), (1.0, 0.0)))

    def __init__(self, force, x):
        self._x = x
        self._k = _samples(force.k, x)
        self._gap = _samples(force.g, x)
        self._coupling = np.eye(2) + _array(force.miu).item() * self._rotation
        self._u = x @ self._coupling.T
        self._rotated = x @ self._rotation.T
        radius = np.linalg.norm(x, axis=-1, keepdims=True)
        self._regular = radius > 0.0
        self._radius = np.where(self._regular, radius, 1.0)
        penetration = radius - self._gap
        self._active = penetration > 0.0
        # f = k a Cx, a = max(r - g, 0)/r, with the same zero-radius guard as Rub.get_f.
        self._factor = np.maximum(penetration, 0.0) / self._radius
        self._radial = x / self._radius**3
        self._gradient = (self._active * self._gap)[..., None] * self._radial[:, None, :]
        self._unit_tangent = (
            self._factor[..., None] * self._coupling + self._u[..., None] * self._gradient
        )
        self.force = self._k * self._factor * self._u

    def jacobian(self):
        # 接触内 ∇a = g x/r³。The force Jacobian is k[a C + (Cx) ∇aᵀ].
        partial_k = self._factor * self._u
        partial_gap = -(self._active * self._k * self._u) / self._radius
        partial_mu = self._k * self._factor * self._rotated
        return self._k[..., None] * self._unit_tangent, np.stack(
            (partial_k, partial_gap, partial_mu), axis=-1
        )

    def directional(self, dx, dp):
        dk, dg, dmu = dp
        d_radius = np.sum(self._x * dx, axis=-1, keepdims=True) / self._radius
        d_rotated = dx @ self._rotation.T
        d_u = dx @ self._coupling.T + dmu * self._rotated
        d_factor = np.einsum("tij,tj->ti", self._gradient, dx) - self._active * dg / self._radius
        d_radial = self._regular * (
            dx / self._radius**3 - 3.0 * self._radial * d_radius / self._radius
        )
        d_gradient = self._active[..., None] * (
            dg * self._radial[:, None, :] + self._gap[..., None] * d_radial[:, None, :]
        )
        # 固定采样活跃集，逐项应用乘积法则。Differentiate the regular closed-contact tangent.
        d_tangent = (
            d_factor[..., None] * self._coupling
            + (self._factor * dmu)[..., None] * self._rotation
            + d_u[..., None] * self._gradient
            + self._u[..., None] * d_gradient
        )
        partial_x = dk * self._unit_tangent + self._k[..., None] * d_tangent
        partial_k = d_factor * self._u + self._factor * d_u
        partial_gap = -(self._active / self._radius) * (
            dk * self._u + self._k * d_u - self._k * self._u * d_radius / self._radius
        )
        partial_mu = (
            dk * self._factor + self._k * d_factor
        ) * self._rotated + self._k * self._factor * d_rotated
        return partial_x, np.stack((partial_k, partial_gap, partial_mu), axis=-1)


prepare_double_gap = partial(_SampledProjection, _DoubleGap)
prepare_coupled_cubic = partial(_SampledProjection, _CoupledCubic)
prepare_rub = partial(_SampledProjection, _Rub)
