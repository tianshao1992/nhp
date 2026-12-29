"""PyTorch event Fourier projection for a unilateral spring."""

import math

import numpy as np
import torch

from ..events import closed_spans, find_crossings
from ..gap_arc import NODES, QUADRATURE, local_terms, short_arc
from ..gap_first import cap_factors, geometry, intervals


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
    if len(pairs) == 2:
        dc, _, a, b = pairs.detach().cpu().flatten().tolist()
        gap = torch.as_tensor(gap, dtype=pairs.dtype, device=pairs.device)
        return pairs.new_tensor(intervals(dc, a, b, gap.detach().item())).reshape(-1, 2)
    gap = torch.as_tensor(gap, dtype=pairs.dtype, device=pairs.device).detach().item()
    arc = short_arc(pairs.detach().cpu().numpy(), gap, 1)
    if arc is not None:
        return pairs.new_tensor(arc.intervals()).reshape(-1, 2)
    phases, _, closed = find_crossings(penetration.detach().cpu().numpy())
    left, right = closed_spans(closed)
    return pairs.new_tensor(np.column_stack((phases[left], phases[right])))


def project_gap(pairs, stiffness, *, gap=0.0):
    """按接触区间投影单侧弹簧力。Project f(θ) = max(k(x(θ) - g), 0).

    Stiffness and gap can be scalar tensors for parameter derivatives.
    擦边时 ∂θ(x - g) = 0，二阶导数可能奇异。
    At grazing, ∂θ(x - g) = 0 and the second derivative can be singular.
    """
    original = pairs
    pairs = penetration_coefficients(pairs, gap)
    stiffness = torch.as_tensor(stiffness, dtype=pairs.dtype, device=pairs.device).reshape(())
    if len(pairs) == 2:
        gap = torch.as_tensor(gap, dtype=pairs.dtype, device=pairs.device)
        return _first_harmonic(original, pairs, stiffness, gap)
    sign = stiffness.detach().sign().item()
    gap = torch.as_tensor(gap, dtype=pairs.dtype, device=pairs.device).detach().item()
    arc = short_arc(original.detach().cpu().numpy(), gap, sign)
    if arc is not None:
        return stiffness * _short_projection(pairs, arc)
    signed_pairs = pairs.detach().cpu().numpy() * sign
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


def _short_projection(pairs, arc):
    """Keep the moving endpoints in the Torch graph, including their curvature."""
    if not len(arc.ends):
        return pairs if arc.complement else pairs * 0.0
    new = pairs.new_tensor
    c, s = new(arc.frame.real), new(arc.frame.imag)
    orders = new(arc.order)
    # The detached maximum supplies an accurate forward value. Perturb every
    # coefficient, including the mean minus the differentiable gap.
    da, db = (pairs - pairs.detach()).unbind(dim=1)
    dc, ds = c * da + s * db, c * db - s * da
    a, b = new(arc.a) + dc, new(arc.b)

    def evaluate(t):
        angle = t[:, None] * orders
        even, odd = local_terms(angle, torch.sin, torch.where)
        sine = angle.sin()
        value = arc.value + dc.sum() + even @ a + odd @ b + sine @ ds
        return value, even, sine

    ends = new(arc.ends)
    for _ in range(2):
        value, even, sine = evaluate(ends)
        slope = even @ (orders * b) - sine @ (orders * a) + (even + 1) @ (orders * ds)
        ends = ends - value / slope
    half = (ends[1] - ends[0]) / 2
    points = ends.mean() + half * new(NODES)
    value, even, sine = evaluate(points)
    cosine = even + 1
    basis = torch.stack((cosine * c - sine * s, cosine * s + sine * c), dim=2)
    cap = half * ((new(QUADRATURE) * value) @ basis.flatten(1)) * new(arc.weights)
    cap = cap.reshape_as(pairs)
    return pairs - cap if arc.complement else cap


def _first_harmonic(original, pairs, stiffness, gap):
    """Differentiate the smaller cap itself, without iterating at a flat root."""
    sign = stiffness.detach().sign().item()
    dc, _, a, b = original.detach().cpu().flatten().tolist()
    radius, complement, height = geometry(dc, a, b, gap.detach().item(), sign)
    if not height:
        return pairs * stiffness if complement else (pairs * stiffness) * 0.0

    side = -sign if complement else sign
    r = torch.hypot(*pairs[1].unbind())
    mean = pairs[0, 0]
    # Forward values use the original dyadics near grazing. Keep all first
    # and second derivatives of R + side*(dc-g) on this regular branch.
    h = height + (r - r.detach()) + side * (mean - mean.detach())
    cosine = -side * mean / r
    half = (
        torch.acos(cosine) if height > 0.5 * radius else 2 * torch.asin(torch.sqrt(0.5 * (h / r)))
    )
    dc_factor, first = cap_factors(
        half, half.sin(), cosine, small=height < (1 - math.cos(0.25)) * radius
    )
    offset = torch.stack((side * r * (dc_factor / math.pi), pairs.new_zeros(())))
    cap = torch.stack((offset, pairs[1] * (first / math.pi)))
    return stiffness * (pairs - cap if complement else cap)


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
