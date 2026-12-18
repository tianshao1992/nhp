"""实 Fourier 变换 / Real Fourier pairs (H + 1, 2, dofs) ↔ histories (dofs, Nt)."""

from numbers import Integral

import torch
from torch.nn.functional import pad


def analyze(x):
    """提取实 Fourier 系数 / Xc = 2 Re(c), Xs = -2 Im(c) for conjugate pairs.

    DC and, for even grids, Nyquist have no conjugate partner or sine component.
    偶数网格的最高频率只有余弦项，不能作为完整的谐波对参与求解。
    """
    if x.ndim != 2 or not x.is_floating_point() or not all(x.shape):
        raise ValueError("expected real floating-point histories of shape (dofs, samples)")
    coefficients = torch.view_as_real(torch.fft.rfft(x, dim=-1)) / x.shape[-1]
    single = coefficients.new_tensor((1, 0))
    paired = coefficients.new_tensor((2, -2))
    end = -1 if x.shape[-1] % 2 == 0 else None
    parts = [coefficients[:, :1] * single, coefficients[:, 1:end] * paired]
    if end is not None:
        parts.append(coefficients[:, -1:] * single)
    return torch.cat(parts, dim=1).permute(1, 2, 0)


def _modes(pairs, samples):
    if (
        pairs.ndim != 3
        or pairs.shape[1] != 2
        or not all(pairs.shape)
        or not pairs.is_floating_point()
    ):
        raise ValueError("expected real Fourier pairs of shape (H + 1, 2, dofs)")
    if (
        not isinstance(samples, Integral)
        or isinstance(samples, bool)
        or samples <= 2 * (len(pairs) - 1)
    ):
        raise ValueError("the time grid must resolve all retained sine and cosine harmonics")
    cosine, sine = pairs.unbind(dim=1)
    # 直流正弦槽不参与计算 / Ignore the dummy DC sine coefficient, including in AD.
    dc = torch.complex(cosine[0], torch.zeros_like(cosine[0]))[:, None] * samples
    modes = torch.complex(cosine[1:], -sine[1:]).T * (samples / 2)
    return torch.cat((dc, modes), dim=1)


def _spectrum(modes, samples, order):
    if order:
        h = torch.arange(modes.shape[1], dtype=modes.real.dtype, device=modes.device)
        modes = modes * (1j * h) ** order
    return pad(modes, (0, samples // 2 + 1 - modes.shape[1]))


def synthesize(pairs, samples, order=0):
    """重构相位导数 / dᵐ exp(ihθ)/dθᵐ = (ih)ᵐ exp(ihθ). Multiply by ωᵐ for time."""
    if order not in (0, 1, 2):
        raise ValueError("the phase derivative order must be 0, 1, or 2")
    modes = _modes(pairs, samples)
    return torch.fft.irfft(_spectrum(modes, samples, order), n=samples, dim=-1)


def phase_history(pairs, samples):
    """一次批量逆变换 / Compute x, dx/dθ and d²x/dθ² in one batched inverse FFT."""
    modes = _modes(pairs, samples)
    spectra = torch.stack([_spectrum(modes, samples, order) for order in (0, 1, 2)])
    return torch.fft.irfft(spectra, n=samples, dim=-1).unbind(dim=0)
