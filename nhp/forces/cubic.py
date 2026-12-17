import torch

from .base import Force


class Cubic(Force):
    """立方弹簧。Cubic spring with f = k x³ and ∂f/∂x = 3 k x²."""

    parameters = ("k",)

    def __init__(self, DOF, k):
        self.k = k
        self.DOF = DOF

    def get_f(self, x, dx, d2x):
        return self.k * x**3


class CoupledCubic(Force):
    """双自由度耦合立方力。Cubic forces fᵢ = kᵢ (xᵢ - xⱼ)³ on a pair of DOFs."""

    parameters = ("k",)

    def __init__(self, DOF, k):
        self.k = k
        self.DOF = DOF

    def get_f(self, x, dx, d2x):
        stiffness = torch.as_tensor(self.k, dtype=x.dtype, device=x.device).reshape(-1, 1)
        relative = x[0] - x[1]
        return stiffness * torch.stack((relative, -relative)) ** 3
