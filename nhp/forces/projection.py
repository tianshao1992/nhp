"""Shared harmonic coefficient layout and Fourier transforms."""

import numpy as np
import torch

from ..harmonic.fourier import analyze, phase_history, synthesize
from ..timing import timed


def projection_for(name):
    """Return the selected harmonic projection without importing the other backend."""
    if name == "ad":
        from .auto.projection import AutoAFT

        return AutoAFT
    if name == "analytic":
        from .analytic.projection import DeriveAFT

        return DeriveAFT
    raise ValueError(f"unknown derivative backend {name!r}; choose 'ad' or 'analytic'")


class HarmonicProjection:
    """两种后端共用的 Fourier 布局。Shared Fourier layout for both backends.

    x(θ) = X₀ + Σₕ [Xcₕ cos(hθ) + Xsₕ sin(hθ)],  θ = ωt.
    数组维度为 (谐波, 余弦/正弦, 自由度)，直流正弦槽为零。
    The axes are (harmonic, cosine/sine, DOF), with a zero DC sine slot.
    """

    def __init__(self, Nh, Nt, Nf, force, device="cpu", *, timing_hook=None):
        if Nh < 1 or Nf < 1 or Nt <= 2 * (Nh - 1):
            raise ValueError("the time grid must resolve all retained sine and cosine harmonics")
        self.Nh = Nh
        self.Nt = Nt
        self.Nf = Nf
        self.force = force
        self.device = torch.device(device)
        self.timing_hook = timing_hook
        self.dFdX = None

    def _dofs(self):
        # Integer arrays name channels. Torch interprets uint8 as a mask,
        # so normalize before both gather and scatter, including after edits.
        dofs = self.force.DOF
        if isinstance(dofs, np.ndarray) and dofs.dtype.kind in "iu":
            return dofs.reshape(-1).tolist()
        if isinstance(dofs, torch.Tensor) and dofs.dtype != torch.bool:
            if not dofs.is_floating_point() and not dofs.is_complex():
                return dofs.reshape(-1).long()
        if isinstance(dofs, (tuple, list)):
            return [int(x) if isinstance(x, np.integer) else x for x in dofs]
        return dofs

    def _harmonic_pairs(self, X, *, local=True):
        pairs = X.reshape(self.Nh, 2, self.Nf).to(dtype=torch.float64)
        if local:
            pairs = pairs[:, :, self._dofs()].reshape(self.Nh, 2, -1)
        return pairs

    @timed("aft.reconstruct")
    def freq_time(self, X, order=0, *, local=False):
        """按相位重构 x 或其导数。Reconstruct x or its phase derivatives.

        dᵐe^(ihθ)/dθᵐ = (ih)ᵐ e^(ihθ). For a time derivative, multiply by ωᵐ.
        物理时间导数需再乘 ωᵐ。local=True 仅重构力元自由度。
        """
        return synthesize(self._harmonic_pairs(X, local=local), self.Nt, order)

    def time_freq(self, x):
        return analyze(x)

    @timed("aft.reconstruct")
    def _reconstruct(self, pairs):
        return phase_history(pairs, self.Nt)

    @timed("aft.sampled_force")
    def _sample_force(self, displacement, velocity, acceleration, *, law=None):
        law = self.force if law is None else law
        force = law.get_f(displacement, velocity, acceleration)
        if force.shape != displacement.shape:
            raise ValueError(
                "force.get_f must return one time history per active degree of freedom"
            )
        return force

    def _sampled_history(self, pairs, *, law=None):
        histories = self._reconstruct(pairs)
        return histories[0], self._sample_force(*histories, law=law)

    @torch.no_grad()
    def force_history(self, X):
        """Return sampled displacement and force on the active DOFs.

        This diagnostic does not change the current projection or derivative
        caches. Force coefficients for event laws still use event integration.
        """
        return self._sampled_history(self._harmonic_pairs(X))

    def _store_force(self, pairs, coefficients):
        if coefficients.shape != pairs.shape:
            raise ValueError("force projection must preserve the local harmonic coefficient layout")
        local = coefficients.reshape(1, -1)
        dofs = torch.arange(self.Nf, device=pairs.device)[self._dofs()].reshape(-1)
        slots = torch.arange(2 * self.Nh, device=pairs.device)[:, None] * self.Nf + dofs
        self._force_indices = slots.flatten()
        self._local_force = local
        self.f_freq = self._scatter_force(local)

    def _scatter_force(self, local):
        # 只在活动自由度上装配力。Scatter F_local to the active DOFs of F_global.
        shape = (local.shape[0], 2 * self.Nh * self.Nf, *local.shape[2:])
        return local.new_zeros(shape).index_copy(1, self._force_indices, local)
