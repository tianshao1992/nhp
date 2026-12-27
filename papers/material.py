"""两篇 2019 年算例共用 / Synthetic cubic crystal in each NDCSI4 sector (SI)."""

from dataclasses import dataclass
from math import cos, pi, sin

from scipy.sparse import csr_matrix

# 示范常数，不拟合原文 / Stable cubic stiffnesses in Pa, not a material identification.
C11, C12, C44 = 246e9, 147e9, 125e9


def rotated(x, cells, angle):
    """Cubic stiffness with crystal axes rotated about the local x axis (radians)."""
    from skfem import Basis, BilinearForm, ElementHex1, ElementVector, MeshHex, asm
    from skfem.helpers import ddot, sym_grad, trace

    # 与 nhp.fem.assemble_h8 相同的 C3D8 映射和 2×2×2 Gauss 规则。
    nodes = cells[:, [6, 2, 5, 7, 1, 3, 4, 0]]
    mesh = MeshHex(x.T.copy(), nodes.T.copy(), sort_t=False)
    basis = Basis(mesh, ElementVector(ElementHex1()), intorder=3)
    c, s = cos(angle), sin(angle)

    def normal(e):
        # nᵀ ε n for n = eₓ, (0,c,s), (0,−s,c).
        mixed = 2 * c * s * e[1, 2]
        return (
            e[0, 0],
            c * c * e[1, 1] + s * s * e[2, 2] + mixed,
            s * s * e[1, 1] + c * c * e[2, 2] - mixed,
        )

    @BilinearForm
    def stiffness(u, v, w):
        e, d = sym_grad(u), sym_grad(v)
        cubic = sum(a * b for a, b in zip(normal(e), normal(d)))
        return C12 * trace(e) * trace(d) + 2 * C44 * ddot(e, d) + (C11 - C12 - 2 * C44) * cubic

    return asm(stiffness, basis)


@dataclass
class Crystal:
    """精确四倍角展开 / K(θ) = A + B cos(4θ) + C sin(4θ), projected through T."""

    mean: csr_matrix
    cosine: csr_matrix
    sine: csr_matrix

    @classmethod
    def assemble(cls, x, cells, t):
        k0, k45, k22 = (t.conj().T @ rotated(x, cells, a) @ t for a in (0, pi / 4, pi / 8))
        mean = (k0 + k45) / 2
        return cls(mean, k0 - mean, k22 - mean)

    def evaluate(self, angle):
        """K and ∂K/∂θ, with θ in radians."""
        c, s = cos(4 * angle), sin(4 * angle)
        return self.mean + c * self.cosine + s * self.sine, 4 * (c * self.sine - s * self.cosine)
