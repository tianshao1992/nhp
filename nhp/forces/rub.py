import torch

from .base import Force


class Rub(Force):
    """二维径向碰摩。Radial contact and tangential rubbing in two coordinates."""

    parameters = ("g", "k", "miu")

    def __init__(self, DOF, g, k, miu):
        self.DOF = DOF
        self.g = g
        self.k = k
        self.miu = miu

    def get_f(self, x, dx, d2x):
        # 径向反力乘方向矩阵。For r = ‖x‖ > 0, f = k max(r - g, 0) (I + μJ)x/r,
        # with J the positive 90° rotation in the contact plane.
        radius = torch.norm(x, dim=0, keepdim=True)
        safe_radius = torch.where(radius > 0, radius, torch.ones_like(radius))
        contact = self.k * torch.relu(radius - self.g) / safe_radius
        coupling = x.new_zeros((2, 2))
        coupling[0, 0] = 1.0
        coupling[1, 0] = self.miu
        coupling[0, 1] = -self.miu
        coupling[1, 1] = 1.0
        return contact * (coupling @ x)
