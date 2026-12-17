"""PyTorch event Fourier projection for a unilateral spring."""

import math

import numpy as np
import torch

from ..events import closed_spans, find_crossings


def penetration_coefficients(pairs, gap):
    """Subtract the gap from the mean and clear the padded DC sine slot."""
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.shape[0] == 0:
        raise ValueError("pairs must have shape (H + 1, 2)")
    gap = torch.as_tensor(gap, dtype=pairs.dtype, device=pairs.device).reshape(())
    dc = torch.stack((pairs[0, 0] - gap, pairs.new_zeros(())))
    return torch.cat((dc[None, :], pairs[1:]), dim=0)


def contact_intervals(pairs, *, gap=0.0):
    """Return the intervals where x(phase) > gap as a tensor of shape (n, 2).

    The input pairs contain [a0, 0], [a1, b1], ... in cosine-sine order.
    Endpoints are detached diagnostic phases in radians on [0, 2π].
    A contact spanning phase zero is listed as two intervals.
    """
    penetration = penetration_coefficients(pairs, gap)
    phases, _, closed = find_crossings(penetration.detach().cpu().numpy())
    left, right = closed_spans(closed)
    return pairs.new_tensor(np.column_stack((phases[left], phases[right])))


def project_gap(pairs, stiffness, *, gap=0.0):
    """按接触区间投影单侧弹簧力。Project f(θ) = max(k(x(θ) - g), 0).

    Stiffness and gap can be scalar tensors for parameter derivatives.
    擦边时 ∂θ(x - g) = 0，二阶导数可能奇异。
    At grazing, ∂θ(x - g) = 0 and the second derivative can be singular.
    """
    pairs = penetration_coefficients(pairs, gap)
    stiffness = torch.as_tensor(stiffness, dtype=pairs.dtype, device=pairs.device).reshape(())
    signed_pairs = pairs.detach().cpu().numpy() * stiffness.detach().sign().item()
    phases, moving, closed = find_crossings(signed_pairs)
    if not np.any(closed):
        return (pairs * stiffness) * 0.0
    if np.all(closed):
        return pairs * stiffness

    phase = pairs.new_tensor(phases)
    moving = torch.as_tensor(moving, device=phase.device)
    closed = torch.as_tensor(closed, device=phase.device)
    orders = torch.arange(1, len(pairs), dtype=pairs.dtype, device=pairs.device)
    a, b = pairs[1:].unbind(dim=1)
    # 根方程 G(θ, p) = x(θ) - g = 0 给出 ∂θ/∂p = -G_p/G_θ。
    # Newton updates from the bracketed root let AD recover -G_p/G_θ
    # and its second derivative at regular crossings. Other cuts stay fixed.
    for _ in range(2):
        angle = phase[:, None] * orders
        cosine, sine = angle.cos(), angle.sin()
        value = pairs[0, 0] + cosine @ a + sine @ b
        slope = (cosine @ (orders * b)) - (sine @ (orders * a))
        regular = moving & (slope != 0)
        denominator = torch.where(regular, slope, 1.0)
        phase = phase - torch.where(regular, value, 0.0) / denominator

    return project_over_intervals(pairs, phase[:-1][closed], phase[1:][closed], scale=stiffness)


def project_over_intervals(pairs, left, right, *, scale=1.0):
    """逐段积分复 Fourier 矩。Integrate the complex Fourier moments.

    ∫ₐᵇ exp(i d θ) dθ = L exp(i d θ_mid) sinc(d L/2),
    where d = m - n, L = b - a, and sinc(z) = sin(z)/z.
    """
    orders = torch.arange(1, pairs.shape[-2], dtype=pairs.dtype, device=pairs.device)
    a, b = pairs[..., 1:, :].unbind(dim=-1)
    length, middle = right - left, (left + right) / 2
    # Test modes 0…H against the complex displacement modes -H…H.
    modes = torch.cat((-orders.flip(0), orders.new_zeros(1), orders))
    difference = modes[None, :] - modes[len(orders) :, None]
    phase_difference = middle[:, None, None] * difference
    half_angle = length[:, None, None] * difference / 2
    small = half_angle.abs() < 1e-3
    safe_angle = torch.where(small, 1.0, half_angle)
    # sinc 在零点用其级数，二阶导数有限。The series keeps sinc smooth at z = 0.
    square = half_angle.square()
    sinc = torch.where(small, 1 - square / 6 + square.square() / 120, safe_angle.sin() / safe_angle)
    interval_moment = length[:, None, None] * sinc * torch.exp(1j * phase_difference)
    positive = torch.complex(a, -b) / 2
    coefficients = torch.cat((positive.conj().flip(-1), pairs[..., :1, 0], positive), dim=-1)
    if pairs.ndim == 2:
        integrated = interval_moment.sum(dim=0) @ coefficients
    else:
        integrated = (interval_moment @ coefficients.unsqueeze(-1)).sum(dim=0).squeeze(-1)
    integrated = scale * integrated
    dc = torch.stack((integrated[0].real / math.tau, pairs.new_zeros(())))
    harmonics = torch.stack((integrated[1:].real, -integrated[1:].imag), dim=1) / math.pi
    return torch.cat((dc[None, :], harmonics))
