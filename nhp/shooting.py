"""周期打靶与事件匹配 / Closure checks and exact propagation between contact events."""

import numpy as np
from scipy.optimize import root

from .forces.analytic.fourier import basis


def wave(q, phase, order=0):
    """一项观测量的相位导数 / Real Fourier pairs for one scalar observable."""
    pairs = np.asarray(q).reshape(-1, 2)
    return basis(phase, len(pairs), order) @ pairs.ravel()


def checked_root(residual, seed, tol=1e-7):
    """对增广方程直接检查残差 / Require closure even if the solver reports success."""
    state = root(residual, seed, tol=1e-10).x
    error = np.linalg.norm(residual(state), np.inf)
    if not np.isfinite(error) or error > tol:
        raise RuntimeError(f"Matching residual {error:.3g}")
    return state, error


def linear_segment(stiffness, w, phase, t, bias, initial, *, damping, drive):
    """事件间精确传递 / x″ + c x′ + kx = F sin(ωt + φ) + bias, unit mass.

    Return [x, v] and its transition matrix for scalar or vector times.
    适用于欠阻尼区间。The phase is measured at the start of this segment.
    """
    d = damping / 2
    if not stiffness > d**2:
        raise ValueError("linear_segment requires underdamping")
    if not damping and stiffness == w**2:
        raise ValueError("undamped resonance requires a secular term")
    natural = np.sqrt(stiffness - d**2)
    cosine, sine = np.cos(natural * t), np.sin(natural * t) / natural
    transition = np.stack(
        [
            np.stack([cosine + d * sine, sine], axis=-1),
            np.stack([-stiffness * sine, cosine - d * sine], axis=-1),
        ],
        axis=-2,
    )
    transition *= np.exp(-d * t)[..., None, None]
    z = -1j * drive / (stiffness - w**2 + 1j * damping * w)

    def steady(angle):
        value = z * np.exp(1j * angle)
        return np.stack((value.real + bias / stiffness, -w * value.imag), axis=-1)

    return steady(phase + w * t) + transition @ (initial - steady(phase)), transition
