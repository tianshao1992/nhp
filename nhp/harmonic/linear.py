"""频域线性算子和缩放求解 / Frequency-domain operators and scaled solves."""

from numbers import Integral

import torch


class DynamicStiffness:
    """实 Fourier 动刚度与 Hill 扰动 / Real Fourier and Hill operators."""

    def __init__(self, model, Nh):
        if not isinstance(Nh, Integral) or isinstance(Nh, bool) or Nh < 1:
            raise ValueError("Nh must be a positive integer including DC")
        self.K, self.C, self.M = model.K, model.C, model.M
        Nf = model.Nf
        size = 2 * int(Nh) * Nf
        if model.max_matrix_bytes is not None and 8 * size**2 > model.max_matrix_bytes:
            raise MemoryError(
                f"one {size} x {size} HB matrix needs {8 * size**2:,} bytes. "
                "Project the model first or increase max_matrix_bytes."
            )
        self.device = model.device
        self.Nh, self.Nf = Nh, Nf
        harmonics = torch.arange(Nh, device=self.device)
        self._harmonic = harmonics[:, None, None].to(torch.float64)
        self._cosine = 2 * Nf * harmonics[:, None] + torch.arange(Nf, device=self.device)
        self._sine = self._cosine + Nf

    def _assemble(self, diagonal, coupling=None):
        """每阶组装 [[D, G], [-G, D]] / Assemble one block per harmonic.

        正弦与余弦的导数决定非对角块的符号。
        The time derivative maps (aₕ, bₕ) to hω(bₕ, -aₕ).
        """
        size = 2 * self.Nh * self.Nf
        matrix = torch.zeros((size, size), dtype=torch.float64, device=self.device)
        cos, sin = self._cosine, self._sine
        diagonal = diagonal.to(matrix)
        matrix[cos[:, :, None], cos[:, None, :]] = diagonal
        matrix[sin[:, :, None], sin[:, None, :]] = diagonal
        if coupling is not None:
            coupling = coupling.to(matrix)
            matrix[cos[:, :, None], sin[:, None, :]] = coupling
            matrix[sin[:, :, None], cos[:, None, :]] = -coupling
        return matrix

    def get_A(self, w):
        """线性平衡块 / Dynamic stiffness, D = K - (hω)²M and G = hωC."""
        h = self._harmonic
        diagonal = self.K - self.M * (h.square() * w * w)
        coupling = self.C * (h * w)
        return self._assemble(diagonal, coupling).unsqueeze(0)

    def get_DADw(self, w):
        """频率切线 / First derivative, D_ω = -2h²ωM and G_ω = hC."""
        h = self._harmonic
        return self._assemble(-self.M * (h.square() * w) * 2, self.C * h).unsqueeze(0)

    def get_D2ADw2(self, w):
        """频率曲率 / Second derivative, D_ωω = -2h²M and G_ωω = 0."""
        return self._assemble(-2 * self.M * self._harmonic.square()).unsqueeze(0)

    def get_B(self, w):
        """Hill 扰动块 / λ and λ² blocks after d/dt → d/dt + λ.

        B₁ = C + 2M(d/dt),  B₂ = M, with the time derivative in Fourier form.
        """
        B1 = self._assemble(self.C, (2 * self._harmonic * w) * self.M)
        B2 = self._assemble(self.M)
        return B1.detach(), B2.detach()

    def get_DBDw(self, w):
        """B₁ 的频率导数 / Frequency derivative of B₁, with G_ω = 2hM."""
        dB1 = self._assemble(torch.zeros_like(self.C), (2 * self._harmonic) * self.M)
        return dB1.detach()


def solve_linear(matrix, rhs):
    """先缩放行和列，再求解 A x = b / Equilibrate rows and columns.

    Solve (D_r⁻¹ A D_c⁻¹)y = D_r⁻¹ b and recover x = D_c⁻¹ y.
    D_r、D_c 取对应方向的最大绝对值。Column norms use the row-scaled matrix.
    """
    tiny = torch.finfo(matrix.dtype).tiny
    row = matrix.abs().amax(dim=-1, keepdim=True).clamp_min(tiny)
    matrix = matrix / row
    column = matrix.abs().amax(dim=-2, keepdim=True).clamp_min(tiny)
    correction = torch.linalg.solve(matrix / column, rhs / row)
    return (correction / column.transpose(-1, -2)).squeeze(-1)


def same_state(q, other, rtol):
    """比较完整的 Fourier 向量 / Compare full states, including phase and DC."""
    scale = max(torch.linalg.vector_norm(q), torch.linalg.vector_norm(other))
    return bool(torch.linalg.vector_norm(q - other) <= rtol * scale)


def is_finite(values):
    return bool(torch.isfinite(values).all())
