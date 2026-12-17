"""叶片环上的采样摩擦。Sampled friction on a ring of blades."""

from functools import cached_property
from math import pi

import numpy as np
import torch

from nhp.forces import Force, Friction
from nhp.forces.analytic.fourier import sampled_basis
from nhp.forces.analytic.sampled_friction import SampledContact
from nhp.loads import HarmonicLoad


class BladeFriction(Force):
    """装配相邻叶片的切向和法向力。Assemble neighbor-to-neighbor contact forces."""

    history_dependent = True
    uses_fft_samples = True
    parameters = ("kx", "ky", "n0", "mu")

    def __init__(self, DOF, kx, ky, n0, mu, af, Nb):
        self.DOF, self.Nb = DOF, Nb
        self.kx, self.ky, self.n0, self.mu = kx, ky, n0, mu
        self.af = torch.as_tensor(af, dtype=torch.float64).detach()
        cosine, sine = self.af.cos(), self.af.sin()
        self.M = torch.stack((cosine, -sine, sine, cosine)).reshape(2, 2)
        self.N = self.M.T
        width = 2 * Nb
        self.interfaces = tuple(
            ((i, i + 1), ((i + 2) % width, (i + 3) % width)) for i in range(0, width, 2)
        )

    def contact_law(self):
        """读取当前参数构造局部元件。Build a local law from the current parameters."""
        return Friction((0, 1), self.kx, self.ky, self.n0, self.mu)

    def get_f(self, x, dx, d2x):
        # r = M(x_l - x_r)，f_l = Mᵀ f(r)，f_r = -f_l。
        # Rotate the relative motion and assemble equal, opposite nodal forces.
        friction = self.contact_law()
        left_force = torch.zeros_like(x)
        right_force = torch.zeros_like(x)
        rotation, inverse = self.M.to(x), self.N.to(x)
        for left, right in self.interfaces:
            displacements = rotation @ (x[left, :] - x[right, :])
            velocities = rotation @ (dx[left, :] - dx[right, :])
            accelerations = rotation @ (d2x[left, :] - d2x[right, :])
            load = inverse @ friction.get_f(displacements, velocities, accelerations)
            left_force[left, :] = load
            right_force[right, :] = -load
        return left_force + right_force

    @torch.no_grad()
    def prepare_analytic(self, pairs, samples, *, displacement):
        """Prepare the assembled force and tangent for sampled blade contacts."""
        if pairs.ndim != 3 or pairs.shape[1:] != (2, 2 * self.Nb) or not len(pairs):
            raise ValueError("blade coefficients must have shape (Nh, 2, 2 * Nb)")
        grid, projection = sampled_basis(len(pairs), samples)
        return _BladeProjection(self, pairs, displacement.detach(), grid, projection)


class _BladeProjection:
    """相邻叶片的解析装配。Use F = Σ Bᵀ F_local and J = Σ Bᵀ J_local B."""

    parameters = ("kx", "ky", "n0", "mu")

    def __init__(self, force, pairs, displacement, grid, projection):
        self._qsize = pairs.size
        self._terms, width = grid.shape[1], pairs.shape[-1]
        self._contacts = []
        rotation = force.M.to(displacement)
        coordinate_map = rotation.cpu().numpy()
        local_law = force.contact_law()
        reaction = np.zeros(self._qsize)
        for left, right in force.interfaces:
            local_time = rotation @ (displacement[left, :] - displacement[right, :])
            contact = SampledContact(local_law, local_time, grid, projection)
            interface = np.zeros((2, width))
            interface[:, left] += coordinate_map
            interface[:, right] -= coordinate_map
            transfer = np.kron(np.eye(self._terms), interface)
            self._contacts.append((transfer, contact))
            reaction += transfer.T @ contact.force.ravel()
        self.force = reaction.reshape(pairs.shape)

    def _assemble(self, direction=None):
        jacobian = np.zeros((self._qsize, self._qsize + len(self.parameters)))
        for transfer, contact in self._contacts:
            if direction is None:
                local = contact.jacobian
            else:
                local_direction = np.r_[
                    transfer @ direction[: self._qsize], direction[self._qsize :]
                ]
                local = contact.directional(local_direction)
            size = transfer.shape[0]
            jacobian[:, : self._qsize] += transfer.T @ local[:, :size] @ transfer
            jacobian[:, self._qsize :] += transfer.T @ local[:, size:]
        return jacobian

    @cached_property
    def jacobian(self):
        return self._assemble()

    def directional(self, direction):
        direction = np.asarray(direction, dtype=float).reshape(self._qsize + len(self.parameters))
        return self._assemble(direction)


def blade_load(dofs, *, blades, nodal_diameter, amplitude):
    """叶片行波激励 / Travelling wave, fⱼ = (A, 0.1A) cos(θ − 2πj Nd/Nb)."""
    if blades < 1 or len(dofs) != 2 * blades:
        raise ValueError("each blade needs one (x, y) pair of DOFs")
    phase = torch.arange(blades, dtype=torch.float64) * (2 * pi * nodal_diameter / blades)
    components = phase.new_tensor((amplitude, 0.1 * amplitude))
    cosine = (phase.cos()[:, None] * components).flatten()
    sine = (phase.sin()[:, None] * components).flatten()
    return HarmonicLoad(dofs, cosine=cosine, sine=sine)


def get_KCM(Nb):
    """每扇区四个坐标 / Local coordinates are (blade x, blade y, rotor x, rotor y)."""
    coupling = 426.0
    blade_x = 1.0
    rotor_x = 1.1 + blade_x + 2 * coupling

    def diagonal(values):
        return torch.diag(torch.tensor(values, dtype=torch.float64).repeat(Nb))

    M = diagonal([1, 1, 426, 426])
    C = diagonal([0.2, 0.1, 0.4, 0])
    K = diagonal([blade_x, 4, rotor_x, 4.4])
    for i in range(Nb):
        blade, rotor = 4 * i, 4 * i + 2
        # 最后一个扇区连接首扇区 / Close the ring at the final sector.
        neighbor = 4 * ((i + 1) % Nb) + 2
        K[blade, rotor] = K[rotor, blade] = -blade_x
        K[rotor, neighbor] = K[neighbor, rotor] = -coupling
    return K, C, M
