"""Real Fourier basis and interval matrices for derived force tangents."""

from functools import lru_cache
from math import pi, tau

import numpy as np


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


@lru_cache(maxsize=32)
def _products(nh):
    order = np.repeat(np.arange(nh), 2)
    shift = np.tile((0.0, -pi / 2), nh)
    return (
        order[:, None] - order,
        order[:, None] + order,
        shift[:, None] - shift,
        shift[:, None] + shift,
    )


def interval_matrix(nh, left, right):
    """按 Petrov 的区间矩计算实基投影。Petrov's real-basis interval moment.

    W[a,b] = diag(w) ∫ₐᵇ B(θ)ᵀ B(θ) dθ.
    权重依次为 1/(2π)、0、1/π。The weights are 1/(2π), 0, and 1/π.
    """
    difference, total, shift_difference, shift_total = _products(nh)
    width, middle = right - left, (left + right) / 2
    difference_term = np.sinc(width * difference / tau) * np.cos(
        middle * difference + shift_difference
    )
    total_term = np.sinc(width * total / tau) * np.cos(middle * total + shift_total)
    matrix = (width / 2) * weights(nh)[:, None] * (difference_term + total_term)
    matrix[:, 1] = 0.0
    return matrix
