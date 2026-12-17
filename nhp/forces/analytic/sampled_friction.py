"""采样 Jenkins 元件的解析导数。Explicit tangents of the sampled Jenkins law."""

from functools import cached_property
from math import tau

import numpy as np
import torch

from .fourier import sampled_basis


class SampledContact:
    """固定活跃历史分支求导。Linearize the selected sampled history.

    Tᵢ = clip(meanᵣ[kx(xᵢ - xᵣ) + sᵣ μ Nᵣ], -μNᵢ, μNᵢ).
    Indices r and signs sᵣ come from the periodic stick-offset update.
    """

    def __init__(self, force, displacement, grid, projection):
        self._grid, self._projection = grid, projection
        self._samples, self._terms = grid.shape
        self._width = displacement.shape[0]
        self._qsize = self._terms * self._width
        self._prescribed = force.a0 is not None
        self._phase = force.phase
        self.parameters = (
            ("kx", "ky", "n0", "mu", "a0") if self._prescribed else ("kx", "ky", "n0", "mu")
        )
        self._param = np.eye(
            len(self.parameters), self._qsize + len(self.parameters), k=self._qsize
        )
        self._kx, self._ky, self._mu = (
            float(force._scalar(value, displacement)) for value in (force.kx, force.ky, force.mu)
        )
        self._x = displacement.cpu().numpy()
        trial, preload = force._normal_trial(displacement)
        normal = torch.relu(trial)
        shear, limit, edges = force._sampled_shear(displacement[0], normal)
        tangent = torch.clamp(shear, min=-limit, max=limit)
        normal_output = normal - torch.relu(preload)
        time_force = tangent[None, :] if self._prescribed else torch.stack((tangent, normal_output))
        self.force = (projection @ time_force.cpu().numpy().T).reshape(
            self._terms // 2, 2, self._width
        )

        self._normal = normal.cpu().numpy()
        self._closed = (trial > 0).cpu().numpy()
        self._preload_active = bool(preload > 0)
        self._reference = edges.remainder(self._samples).cpu().numpy()
        self._sign = np.where(edges.cpu().numpy() < self._samples, -1, 1)
        self._inside = ((shear >= -limit) & (shear <= limit)).cpu().numpy()
        self._clamp_sign = ((shear > limit) | (limit < 0)).cpu().numpy().astype(float)
        self._clamp_sign -= ((shear < -limit) & (limit > 0)).cpu().numpy()

    @cached_property
    def _normal_jacobian(self):
        jacobian = np.broadcast_to(self._param[2], (self._samples, self._param.shape[-1])).copy()
        if self._prescribed:
            jacobian[:, -1] = np.sin(np.arange(self._samples) * (tau / self._samples) + self._phase)
        else:
            jacobian[:, 1 : self._qsize : 2] = self._ky * self._grid
            jacobian[:, self._qsize + 1] = self._x[1]
        return jacobian * self._closed[:, None]

    @cached_property
    def _relative_basis(self):
        return (self._grid - self._grid[self._reference]).mean(axis=0)

    def _project_tangents(self, shear_jacobian, normal_jacobian):
        # 夹紧点沿 PyTorch 的分支选择输入或边界切线。
        # Use the same input/bound derivative as clamp for the selected branch.
        if self._prescribed:
            samples = shear_jacobian[:, None, :]
        else:
            samples = np.stack((shear_jacobian, normal_jacobian), axis=1)
        return (self._projection @ samples.reshape(self._samples, -1)).reshape(self._qsize, -1)

    def _shear_jacobian(self, limit_jacobian, stiffness, relative_change):
        shear = (self._sign[..., None] * limit_jacobian[self._reference]).mean(axis=0)
        shear[:, : self._qsize : self._width] += stiffness * self._relative_basis
        shear[:, self._qsize] += relative_change
        return np.where(self._inside[:, None], shear, self._clamp_sign[:, None] * limit_jacobian)

    @cached_property
    def jacobian(self):
        # L = μN gives L_y = μ N_y + N μ_y, y = [X, p].
        limit_jacobian = self._mu * self._normal_jacobian + np.outer(self._normal, self._param[3])
        x = self._x[0]
        relative = (x - x[self._reference]).mean(axis=0)
        shear = self._shear_jacobian(limit_jacobian, self._kx, relative)
        normal = self._normal_jacobian - self._preload_active * self._param[2]
        return self._project_tangents(shear, normal)

    def directional(self, direction):
        """对固定分支的切线求方向导数。Differentiate J along v within the selected branches."""
        direction = np.asarray(direction, dtype=float).reshape(self._param.shape[-1])
        dkx, dky, _, dmu = self._param[:4] @ direction
        normal_change = np.zeros_like(self._normal_jacobian)
        if not self._prescribed:
            normal_change[:, 1 : self._qsize : 2] = dky * self._grid
            normal_change[:, self._qsize + 1] = self._grid @ direction[1 : self._qsize : 2]
            normal_change *= self._closed[:, None]
        # D_v L_y = μ D_v N_y + (D_v μ) N_y + (D_v N) μ_y.
        limit_change = self._mu * normal_change + dmu * self._normal_jacobian
        limit_change += np.outer(self._normal_jacobian @ direction, self._param[3])
        relative_change = self._relative_basis @ direction[: self._qsize : self._width]
        shear_change = self._shear_jacobian(limit_change, dkx, relative_change)
        return self._project_tangents(shear_change, normal_change)


@torch.no_grad()
def prepare(force, pairs, samples, *, displacement):
    """Reuse the sampled branch states and evaluate analytic derivatives."""
    width = 1 if force.a0 is not None else 2
    if pairs.ndim != 3 or pairs.shape[1:] != (2, width) or not len(pairs):
        raise ValueError("friction coefficients must have shape (Nh, 2, active DOFs)")
    grid, projection = sampled_basis(len(pairs), samples)
    return SampledContact(force, displacement.detach(), grid, projection)
