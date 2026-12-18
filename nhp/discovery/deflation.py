"""已知解消去 / Shifted inverse-square deflation for regular roots."""

import numpy as np


class DeflationPole(ArithmeticError):
    """精确命中已知解或超出浮点范围 / The deflated system is undefined here."""


def deflate(residual, jacobian, roots, *, scale=1.0):
    """Return F = mR and its Jacobian, m = ∏ᵢ (1 + scale² / ‖x − rᵢ‖²).

    scale 与 x 同量纲。Exact hits on a known root raise DeflationPole,
    so a multi-start search can skip that seed. Verify the original residual
    and distance from known roots before reporting a new solution.
    """
    if not 0 < scale < np.inf:
        raise ValueError("scale must be positive and finite")
    known = [np.asarray(q, dtype=float).ravel() for q in roots]
    if not known:
        return residual, jacobian
    known = np.stack(known)
    if not np.isfinite(known).all():
        raise ValueError("known roots must be finite")

    def multiplier(x):
        x = np.asarray(x, dtype=float)
        if x.shape != known.shape[1:]:
            raise ValueError("a flat state of the same size as each known root is required")
        # 用无量纲距离，避免直接形成各个逆距离因子的乘积导数。
        # ∇log m = −2 Σᵢ dᵢ / (scale ‖dᵢ‖² (1 + ‖dᵢ‖²)).
        try:
            with np.errstate(divide="raise", over="raise", invalid="raise"):
                d = (x - known) / scale
                d2 = np.sum(d * d, axis=1, keepdims=True)
                m = np.prod(1 + 1 / d2)
                gradient = -2 / scale * np.sum(d / d2 / (1 + d2), axis=0)
        except FloatingPointError as exc:
            raise DeflationPole("singular deflation factor, change the seed or scale") from exc
        return m, gradient

    def value(x):
        m, _ = multiplier(x)
        return m * residual(x)

    def tangent(x):
        m, gradient = multiplier(x)
        return m * (jacobian(x) + np.outer(residual(x), gradient))

    return value, tangent
