"""Normalized amplitude section / 固定选定实系数的范数，释放一个参数。"""

from collections.abc import Callable
from dataclasses import dataclass

import torch

from ..local.newton import _newton


@dataclass(frozen=True)
class AmplitudeTangent:
    """Optional matrix-free blocks for one free parameter.

    solve(b) returns J⁻¹ b for a flat vector. column is the flat derivative
    with respect to the free parameter. Requires a nonsingular state Jacobian.
    固定参数的切线奇异时，应改用完整增广矩阵。
    """

    solve: Callable[[torch.Tensor], torch.Tensor]
    column: torch.Tensor

    def bordered(self, row, rhs):
        """[J g; tᵀ 0] [x; s] = [b; c]. Reuse the same solver for b and g."""
        if self.column.shape != row.shape or rhs.shape != (1, row.numel() + 1):
            raise ValueError("Inconsistent amplitude tangent dimensions")
        u = self.solve(rhs[0, :-1])
        v = self.solve(self.column)
        pivot = row @ v
        scale = torch.linalg.vector_norm(row) * torch.linalg.vector_norm(v)
        if not abs(pivot) > torch.finfo(row.dtype).eps * scale:
            raise ArithmeticError("Unresolved amplitude Schur complement")
        ds = (row @ u - rhs[0, -1]) / pivot
        return torch.cat((u - ds * v, ds[None]))[None]


def correct_amplitude(equations, seed, mask, amplitude, *, tol=1e-12, max_iter=12):
    """Correct R(z)=0 at ||z[mask]|| = amplitude, leaving z[-1] free.

    Use the same (1,n) double state and n-1 equations as refine_turn.
    mask selects physical coefficients, excluding the continuation parameter.
    equations may return an AmplitudeTangent instead of a dense Jacobian.
    初值须含非零响应。将选定分量等比缩放，保留初值方向所在的半球。
    The norm alone cannot identify a unique branch. Check continuity separately.
    """
    if (
        seed.ndim != 2
        or seed.shape[0] != 1
        or seed.shape[1] < 2
        or seed.dtype != torch.float64
        or mask.shape != (seed.shape[1],)
        or mask.dtype != torch.bool
        or mask.device != seed.device
        or mask[-1]
        or not torch.isfinite(seed).all()
        or not 0 < tol < amplitude < float("inf")
        or max_iter < 0
    ):
        raise ValueError("Expected a finite double seed, coefficient mask and resolved amplitude")
    u = seed[:, mask]
    length = torch.linalg.vector_norm(u)
    if not tol < length < float("inf"):
        raise ValueError("A nonzero seed is required on the selected harmonics")
    guess = seed.clone()
    guess[:, mask] = (u / length) * amplitude

    def augmented(z, jacobian):
        residual, tangent = equations(z, jacobian)
        # 除以 2A，保证接近临界点时约束行的范数仍约为 1。
        # (a² - A²)/(2A) has the same units as the selected coefficients.
        a = z[:, mask]
        section = ((a / amplitude) * a).sum(dim=1, keepdim=True) * 0.5 - amplitude * 0.5
        if jacobian:
            row = torch.zeros_like(z)
            row[:, mask] = a / amplitude
            if isinstance(tangent, AmplitudeTangent):
                return torch.cat((residual, section), dim=1), lambda rhs: tangent.bordered(
                    row[0, :-1], rhs
                )
            tangent = torch.cat((tangent, row[:, None]), dim=1)
        return torch.cat((residual, section), dim=1), tangent

    def same_side(z):
        return (z[:, mask] * u).sum() > 0

    z, _, _, status = _newton(
        guess, augmented, torch.ones_like(seed), tol, max_iter, same_side, None
    )
    if status != "converged":
        raise ArithmeticError(f"Amplitude correction failed: {status}")
    return z
