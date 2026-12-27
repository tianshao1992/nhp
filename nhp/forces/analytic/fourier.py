"""Real Fourier basis and interval matrices for derived force tangents."""

from decimal import Decimal, localcontext
from functools import lru_cache
from math import cos, pi, sin, tau

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.special import roots_legendre


def basis(phase, nh, order=0):
    """实 Fourier 基及相位导数。Real Fourier basis and phase derivatives.

    ∂θᵐ cos(hθ) = hᵐ cos(hθ + mπ/2), with the same shift for sin(hθ).
    """
    harmonic = np.arange(nh)
    angle = np.asarray(phase)[..., None] * harmonic + order * pi / 2
    scale = harmonic**order
    result = np.stack((scale * np.cos(angle), scale * np.sin(angle)), axis=-1)
    result[..., 0, :] = (float(order == 0), 0.0)
    return result.reshape(*result.shape[:-2], 2 * nh)


@lru_cache(maxsize=32)
def weights(nh):
    values = np.full(2 * nh, 1.0 / pi)
    values[:2] = (1.0 / tau, 0.0)
    values.setflags(write=False)
    return values


@lru_cache(maxsize=32)
def sampled_basis(nh, samples):
    matrix = basis(np.arange(samples) * tau / samples, nh)
    projection = (tau / samples * weights(nh))[:, None] * matrix.T
    matrix.setflags(write=False)
    projection.setflags(write=False)
    return matrix, projection


def interval_matrix(nh, left, right):
    """按 Petrov 的区间矩计算实基投影。Petrov's real-basis interval moment.

    W[a,b] = diag(w) ∫ₐᵇ B(θ)ᵀ B(θ) dθ.
    权重依次为 1/(2π)、0、1/π。The weights are 1/(2π), 0, and 1/π.
    """
    width, middle = right - left, (left + right) / 2
    if width == tau:
        # 全周期的常值载荷不应泄漏到高阶。sin(0θ) is a dummy coefficient.
        matrix = np.eye(2 * nh)
        matrix[1, 1] = 0.0
        return matrix
    # 每个频率只积分一次。Products involve only i+j and i−j, even for a tiny panel.
    h = np.arange(1 - nh, 2 * nh - 1)
    scale = (width / 2) * np.sinc(width * h / tau)

    def blocks(values):
        # Consecutive windows store diagonals and anti-diagonals without index grids.
        windows = np.lib.stride_tricks.sliding_window_view(values, nh)
        return windows[:nh, ::-1], windows[nh - 1 :]

    cd, cs = blocks(scale * np.cos(middle * h))
    sd, ss = blocks(scale * np.sin(middle * h))
    matrix = np.empty((2 * nh, 2 * nh))
    matrix[0::2, 0::2] = cd + cs
    matrix[1::2, 1::2] = cd - cs
    matrix[1::2, 0::2] = ss + sd
    matrix[0::2, 1::2] = ss - sd
    matrix *= weights(nh)[:, None]
    matrix[:, 1] = 0.0
    return matrix


class IntervalAction:
    """Apply W[a,b] to a vector using the exact interval spectrum.

    P_j = Σ c_k m_{j−k},  |j|,|k|≤H,  m_l = ∫ₐᵇ exp(−ilθ)dθ/(2π).
    只取中间的系数。至少 4H+1 点时，两端回卷不污染保留频带。
    No time sampling or smoothing of the contact boundary is involved.
    """

    def __init__(self, nh, left, right):
        self.order = h = nh - 1
        if right - left == tau:
            self.kernel = None
            return
        indices = np.arange(-2 * h, 2 * h + 1)
        fraction = (right - left) / tau
        moments = fraction * np.sinc(fraction * indices) * np.exp(-0.5j * (left + right) * indices)
        self.kernel = fft(moments, next_fast_len(4 * h + 1))

    def __matmul__(self, vector):
        h = self.order
        a, b = np.asarray(vector).reshape(h + 1, 2).T
        if self.kernel is None:
            result = np.asarray(vector, dtype=float).ravel().copy()
            result[1] = 0.0
            return result
        positive = 0.5 * (a[1:] - 1j * b[1:])
        spectrum = np.r_[positive[::-1].conj(), a[0], positive]
        product = ifft(fft(spectrum, len(self.kernel)) * self.kernel)
        # c is indexed from −H, m from −2H, so DC is at index 3H.
        retained = 2 * product[3 * h : 4 * h + 1]
        retained[0] = retained[0].real / 2
        return np.column_stack((retained.real, -retained.imag)).ravel()


def _center_value(pairs, middle, stiffness, preload, gap):
    """Evaluate N(m) = P + k (d(m) − g) before rounding its large terms.

    仅在严重相消时加精计算一个标量。Normalize one unit phasor and reuse it
    for every order, so angle errors correspond to a common phase shift.
    """
    with localcontext() as ctx:
        ctx.prec = 36
        c, s = Decimal(cos(middle)), Decimal(sin(middle))
        norm = (c * c + s * s).sqrt()
        c, s = c / norm, s / norm
        u, v = Decimal(1), Decimal(0)
        value = Decimal(float(pairs[0, 0])) - Decimal(float(gap))
        for a, b in pairs[1:]:
            u, v = u * c - v * s, u * s + v * c
            value += u * Decimal(float(a)) + v * Decimal(float(b))
        return float(Decimal(float(preload)) + Decimal(float(stiffness)) * value)


_NODES, _WEIGHTS = roots_legendre(16)


def normal_moment(moment, coefficients, left, right, pairs, *, stiffness=1, preload=0, gap=0):
    """Project one closed normal panel, retaining the analytic moment for its tangent.

    coefficients holds the trial force P + k(d − g). If the mean on a short
    panel nearly cancels, integrate about m instead of subtracting large moments.
    仅在已定位的事件区间内积分。最高乘积频率 2H 对应半窗相位跨度至多 1。
    """
    result = moment @ coefficients
    width = right - left
    nh = len(pairs)
    if (nh - 1) * width > 1 or abs(result[0]) > 1e-4 * width / tau * np.sum(abs(coefficients)):
        return result
    middle = (left + right) / 2
    center = _center_value(pairs, middle, stiffness, preload, gap)
    h = np.arange(1, nh)
    c, s = np.cos(middle * h), np.sin(middle * h)
    a, b = pairs[1:].T
    # cos(ht) − 1 = −2 sin²(ht/2) avoids a second cancellation near t=0.
    t = (width / 2) * _NODES
    ht = t[:, None] * h
    delta = (-2 * np.sin(ht / 2) ** 2) @ (a * c + b * s) + np.sin(ht) @ (b * c - a * s)
    values = center + stiffness * delta
    return (width / 2) * weights(nh) * (basis(middle + t, nh).T @ (_WEIGHTS * values))
