"""Analytic sampled Fourier projection and derivatives for a cubic spring."""

from functools import cached_property

import numpy as np

from .fourier import sampled_basis


class _CubicProjection:
    """立方力采样并解析求导。Sample f = k x³ and differentiate it explicitly."""

    def __init__(self, force, pairs, samples):
        nh, _, width = pairs.shape
        self._size = pairs.size
        self._basis, self._projection = sampled_basis(nh, samples)
        self._slots = np.arange(self._size).reshape(2 * nh, width).T
        self._displacement = self._basis @ pairs.reshape(2 * nh, width)
        stiffness = force.k.detach().cpu().numpy() if hasattr(force.k, "detach") else force.k
        stiffness = np.array(stiffness, dtype=np.float64, copy=True)
        self.parameters = ("k",) if stiffness.size == 1 else ()
        self._stiffness = np.broadcast_to(stiffness, (width, samples)).T
        self.force = (self._projection @ (self._stiffness * self._displacement**3)).reshape(
            pairs.shape
        )

    def _assemble(self, displacement_factor, stiffness_factor):
        jacobian = np.zeros((self._size, self._size + len(self.parameters)))
        # 每个自由度独立装配 F_X = P diag(3 k x²) B，B 重构位移，P 投影力。
        # B reconstructs x and P projects the force. Each channel has its own block.
        blocks = (self._projection * displacement_factor.T[:, None, :]) @ self._basis
        jacobian[self._slots[:, :, None], self._slots[:, None, :]] = blocks
        if self.parameters:
            jacobian[:, -1] = (self._projection @ stiffness_factor).ravel()
        return jacobian

    @cached_property
    def jacobian(self):
        x = self._displacement
        return self._assemble(3 * self._stiffness * x**2, x**3)

    def directional(self, direction):
        # 方向导数沿 (δX, δk) 计算。D(3 k x²) = 6 k x δx + 3 x² δk.
        direction = np.asarray(direction, dtype=np.float64).reshape(
            self._size + len(self.parameters)
        )
        x, k = self._displacement, self._stiffness
        dx = self._basis @ direction[: self._size].reshape(self._slots.T.shape)
        dk = direction[-1] if self.parameters else 0.0
        return self._assemble(6 * k * x * dx + 3 * dk * x**2, 3 * x**2 * dx)


def prepare(force, pairs, samples):
    """Prepare force and derivatives in flattened (harmonic, component, channel) order."""
    return _CubicProjection(force, pairs, samples)
