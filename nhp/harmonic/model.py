"""物理矩阵 / The physical model is independent of the Fourier truncation."""

from math import tau

import torch
from scipy.linalg import eigvalsh

from .linear import DynamicStiffness, is_finite


class Model:
    """物理坐标中的 Mẍ + Cẋ + Kx / Physical matrices independent of harmonic order."""

    def __init__(self, *, K, C, M, device="cpu", max_matrix_bytes=None):
        self.device = torch.device(device)
        self.max_matrix_bytes = max_matrix_bytes

        def matrix(value):
            if torch.as_tensor(value).is_complex():
                raise ValueError("physical matrices must be real")
            a = torch.as_tensor(value, dtype=torch.float64, device=self.device)
            return a.reshape(1, 1) if a.ndim == 0 else a

        self.K, self.C, self.M = map(matrix, (K, C, M))
        shape = self.K.shape
        if (
            len(shape) != 2
            or shape[0] == 0
            or shape[0] != shape[1]
            or self.C.shape != shape
            or self.M.shape != shape
        ):
            raise ValueError("M, C and K must be nonempty square matrices of the same size")
        if not all(is_finite(a) for a in (self.K, self.C, self.M)):
            raise ValueError("physical matrices must be finite")
        self.Nf = shape[0]

    def harmonics(self, Nh):
        """为每个 Fourier 阶次生成线性算子 / Nh counts DC and positive orders."""
        return DynamicStiffness(self, Nh)

    def natural_frequencies(self):
        """无阻尼固有频率 / Solve Kφ = (2πf)²Mφ and return f in Hz."""
        return eigvalsh(self.K.detach().cpu().numpy(), self.M.detach().cpu().numpy()) ** 0.5 / tau
