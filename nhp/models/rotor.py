"""转子算例输入 / Read the rotor example from MATLAB."""

from pathlib import Path

import torch

from nhp.harmonic import DynamicStiffness, Model

# nhp/models/rotor.py → repository root. Same file as Benchmark --model.
ROTOR_MODEL = Path(__file__).resolve().parents[2] / "matlab.mat"


def load_rotor_matrices(path):
    """读取转子模型 / Load M₀, C₀, C₁, K₀, K₁, K₂ from a MATLAB v7.3 file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"转子算例需要 MATLAB 模型文件 {path}")

    import h5py

    with h5py.File(path, "r") as data:
        group = data["Model"]
        names = ("M0", "C0", "C1", "K0", "K1", "K2")
        # 恢复 MATLAB 的行列顺序。 / MATLAB stores the axes in reverse order in HDF5.
        return tuple(
            torch.as_tensor(group[name][...].T.copy(), dtype=torch.float64) for name in names
        )


class RotorModel(Model):
    """同步转速模型 / C(ω)=C₀+ωC₁, K(ω)=K₀+ωK₁+ω²K₂."""

    def __init__(self, M, C0, C1, K0, K1, K2, device="cpu"):
        super().__init__(K=K0, C=C0, M=M, device=device)
        self.C1, self.K1, self.K2 = (
            torch.as_tensor(a, dtype=torch.float64, device=self.device) for a in (C1, K1, K2)
        )
        if any(a.shape != self.M.shape for a in (self.C1, self.K1, self.K2)):
            raise ValueError("all rotor matrices must have the same shape")

    def harmonics(self, Nh):
        return _RotorStiffness(self, Nh)


class _RotorStiffness(DynamicStiffness):
    def __init__(self, model, Nh):
        super().__init__(model, Nh)
        self.K0, self.C0 = self.K, self.C
        self.C1, self.K1, self.K2 = model.C1, model.K1, model.K2

    def get_A(self, w):
        """线性平衡块 / Dynamic stiffness, D = K(ω) - (hω)²M and G = hωC(ω)."""
        hw = self._harmonic * w
        stiffness = self.K0 + self.K1 * w + self.K2 * w**2
        damping = self.C0 + self.C1 * w
        return self._assemble(stiffness - self.M * hw.square(), damping * hw).unsqueeze(0)

    def get_DADw(self, w):
        """频率切线 / Differentiate both rotor coefficients and the harmonic factors.

        D_ω = K₁ + 2ωK₂ - 2h²ωM,  G_ω = hC₀ + 2hωC₁.
        """
        h = self._harmonic
        diagonal = self.K1 + 2 * self.K2 * w - 2 * self.M * h.square() * w
        coupling = self.C0 * h + self.C1 * (h * w) * 2
        return self._assemble(diagonal, coupling).unsqueeze(0)

    def get_D2ADw2(self, w):
        """频率曲率 / Second derivative, D_ωω = 2(K₂ - h²M) and G_ωω = 2hC₁."""
        h = self._harmonic
        return self._assemble(2 * (self.K2 - h.square() * self.M), 2 * h * self.C1).unsqueeze(0)

    def get_B(self, w):
        """在给定转速展开 Hill 扰动 / Expand in λ at fixed ω.

        B₁ = C(ω) + 2M(d/dt),  B₂ = M.
        """
        damping = self.C0 + self.C1 * w
        B1 = self._assemble(damping, (2 * self._harmonic * w) * self.M)
        B2 = self._assemble(self.M)
        return B1, B2

    def get_DBDw(self, w):
        """B₁ 的频率切线 / Derivative of B₁ with D_ω = C₁ and G_ω = 2hM."""
        return self._assemble(self.C1, (2 * self._harmonic) * self.M)
