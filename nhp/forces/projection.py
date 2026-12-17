"""Shared harmonic coefficient layout and Fourier transforms."""

import torch
import torch.fft as tfft
from torch.nn.functional import pad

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

    def _harmonic_pairs(self, X, *, local=True):
        pairs = X.reshape(self.Nh, 2, self.Nf).to(dtype=torch.float64)
        if local:
            pairs = pairs[:, :, self.force.DOF].reshape(self.Nh, 2, -1)
        return pairs

    def _fft_modes(self, pairs):
        # 正频率复系数用 Xcₕ - i Xsₕ，实信号的共轭对各占一半。
        # For h > 0, rFFT stores Nt (Xcₕ - i Xsₕ)/2, and the DC bin is Nt X₀.
        cosine, sine = pairs.unbind(dim=1)
        modes = torch.complex(cosine, -sine).T * (self.Nt / 2)
        return torch.cat(
            (
                torch.complex(cosine[0], torch.zeros_like(cosine[0]))[:, None] * self.Nt,
                modes[:, 1:],
            ),
            dim=1,
        )

    def _spectrum(self, modes, order):
        if order:
            harmonic = torch.arange(self.Nh, dtype=modes.real.dtype, device=modes.device)
            modes = modes * (1j * harmonic) ** order
        return pad(modes, (0, self.Nt // 2 + 1 - self.Nh))

    @timed("aft.reconstruct")
    def freq_time(self, X, order=0, *, local=False):
        """按相位重构 x 或其导数。Reconstruct x or its phase derivatives.

        dᵐe^(ihθ)/dθᵐ = (ih)ᵐ e^(ihθ). For a time derivative, multiply by ωᵐ.
        物理时间导数需再乘 ωᵐ。local=True 仅重构力元自由度。
        """
        if order not in (0, 1, 2):
            raise ValueError("the phase derivative order must be 0, 1, or 2")
        modes = self._fft_modes(self._harmonic_pairs(X, local=local))
        return tfft.irfft(self._spectrum(modes, order), n=self.Nt, dim=-1)

    def time_freq(self, x):
        # 从复频谱恢复实系数。Recover Xcₕ = 2 Re(cₕ) and Xsₕ = -2 Im(cₕ), h > 0.
        coefficients = torch.view_as_real(tfft.rfft(x, dim=-1)) / self.Nt
        dc_scale = coefficients.new_tensor((1, 0))
        harmonic_scale = coefficients.new_tensor((2, -2))
        coefficients = torch.cat(
            (coefficients[:, :1] * dc_scale, coefficients[:, 1:] * harmonic_scale), dim=1
        )
        return coefficients.permute(1, 2, 0)

    @timed("aft.reconstruct")
    def _reconstruct(self, pairs):
        modes = self._fft_modes(pairs)
        spectra = torch.stack([self._spectrum(modes, order) for order in (0, 1, 2)])
        return tfft.irfft(spectra, n=self.Nt, dim=-1).unbind(dim=0)

    @timed("aft.sampled_force")
    def _sample_force(self, displacement, velocity, acceleration):
        force = self.force.get_f(displacement, velocity, acceleration)
        if force.shape != displacement.shape:
            raise ValueError(
                "force.get_f must return one time history per active degree of freedom"
            )
        return force

    def _sampled_history(self, pairs):
        histories = self._reconstruct(pairs)
        return histories[0], self._sample_force(*histories)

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
        dofs = self.force.DOF
        if isinstance(dofs, tuple):
            dofs = list(dofs)
        dofs = torch.arange(self.Nf, device=pairs.device)[dofs].reshape(-1)
        slots = torch.arange(2 * self.Nh, device=pairs.device)[:, None] * self.Nf + dofs
        self._force_indices = slots.flatten()
        self._local_force = local
        self.f_freq = self._scatter_force(local)

    def _scatter_force(self, local):
        # 只在活动自由度上装配力。Scatter F_local to the active DOFs of F_global.
        shape = (local.shape[0], 2 * self.Nh * self.Nf, *local.shape[2:])
        return local.new_zeros(shape).index_copy(1, self._force_indices, local)
