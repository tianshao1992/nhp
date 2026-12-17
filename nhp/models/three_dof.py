"""三个带双侧限位的自由度 / Three masses with symmetric stops."""

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import DoubleGap


def double_gap_problem(*, harmonics, samples, derivatives="ad", timing_hook=None):
    model = Model(
        K=[[7000, -2000, 0], [-2000, 6000, -4000], [0, -4000, 4000]],
        C=[[2.8, -0.3, 0], [-0.3, 0.38, 0.08], [0, -0.08, 0.08]],
        M=[[2, 0, 0], [0, 1, 0], [0, 0, 1.5]],
    )
    dofs = (0, 1, 2)
    gaps = model.M.new_tensor([[2e-3], [4e-3], [6e-3]])
    fn = DoubleGap(dofs, g=gaps, k=10000)
    fl = HarmonicLoad(dofs, cosine=4)
    config = HBConfig(harmonics=harmonics, samples=samples, derivatives=derivatives)
    return HarmonicBalance(model, fl, fn, config, timing_hook=timing_hook)
