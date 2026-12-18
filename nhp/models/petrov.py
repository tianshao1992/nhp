"""Petrov 论文和教学案例共用的低维模型 / Shared benchmark oscillators."""

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Friction
from nhp.harmonic import DynamicStiffness


def friction_contact(
    *, kx=30.0, ky=40.0, n0=300.0, mu=0.3, harmonics=10, derivatives="analytic", balanced=True
):
    """Petrov & Ewins (2003), Fig. 8. 法向内力为 N − max(N₀, 0).

    Remove preload compensation for the printed Eq. (36) via the DC load.
    """
    model = Model(K=[[40, 0], [0, 80]], C=[[0.4, 0], [0, 0.4]], M=[[1, 0], [0, 1]])
    load = HarmonicLoad((0, 1), sine=100, dc=(0, 0 if balanced else -max(n0, 0)))
    force = Friction((0, 1), kx=kx, ky=ky, n0=n0, mu=mu, integration="event")
    return HarmonicBalance(model, load, force, HBConfig(harmonics, 512, derivatives))


class _LossBlocks(DynamicStiffness):
    """式 (22) 的阻尼块 hω(1.6/ω) = 1.6 h，其频率导数为零。"""

    def get_A(self, w):
        h = self._harmonic
        return self._assemble(self.K - self.M * (h * w) ** 2, 1.6 * h).unsqueeze(0)


class StructuralLoss(Model):
    """仅用于 GT2006-90147 的定频方程 / Phase-domain structural loss."""

    def harmonics(self, Nh):
        if self.Nf != 1 or self.C.item() != 0:
            raise ValueError("GT2006 loss model needs a scalar oscillator and C=0")
        return _LossBlocks(self, Nh)
