"""一阶谐波外载及频率导数 / First-harmonic loads and frequency derivatives."""

from copy import copy

import torch


class HarmonicLoad:
    """定幅外载 / Constant amplitudes, f(θ) = F₀ + F_c cos θ + F_s sin θ."""

    def __init__(self, DOF, *, cosine=0.0, sine=0.0, dc=0.0):
        self.DOF, self.cosine, self.sine, self.dc = DOF, cosine, sine, dc

    def bind(self, Nh, Nf, device="cpu"):
        """将物理外载放入对应 Fourier 槽 / Bind a fresh copy to this HB layout."""
        load = copy(self)
        load.Nh, load.Nf, load.device = Nh, Nf, torch.device(device)
        coefficients = torch.zeros((2 * Nh, Nf), dtype=torch.float64, device=device)
        indices = torch.as_tensor(self.DOF, device=device).reshape(-1)
        if indices.is_floating_point() or indices.is_complex() or indices.dtype == torch.bool:
            raise ValueError("load DOFs must be integers")
        indices = indices.long()
        if (
            not len(indices)
            or indices.min() < 0
            or indices.max() >= Nf
            or indices.unique().numel() != len(indices)
        ):
            raise ValueError("require distinct load DOFs in [0, Nf)")
        for slot, values in ((0, self.dc), (2, self.cosine), (3, self.sine)):
            values = torch.as_tensor(values, dtype=torch.float64, device=device)
            if not torch.isfinite(values).all():
                raise ValueError("load coefficients must be finite")
            if slot < 2 * Nh:
                coefficients[slot, indices] = values
            elif values.any():
                raise ValueError("a first-harmonic load requires harmonics >= 1")
        load._coefficients = coefficients.reshape(1, -1)
        return load

    def get_f(self, w):
        return self._coefficients.clone()

    def get_dfdw(self, w):
        return torch.zeros_like(self._coefficients)

    get_d2fdw2 = get_dfdw


class UnbalanceLoad(HarmonicLoad):
    """同步不平衡激励 / Synchronous unbalance, F(ω) = ω²U.

    cosine、sine 给出 U 的系数。Supply the cosine and sine coefficients before scaling by ω².
    """

    def get_f(self, w):
        return self._coefficients * w**2

    def get_dfdw(self, w):
        return self._coefficients * w * 2

    def get_d2fdw2(self, w):
        return 2 * self._coefficients
