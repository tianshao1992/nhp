"""同步不平衡激励下的二维碰摩 / Rotor rub under synchronous unbalance."""

from math import sqrt, tau

from nhp import FrequencySweep, HarmonicBalance, HBConfig, Model, UnbalanceLoad
from nhp.forces import Rub
from nhp.tools import Display, Experiment


def main():
    args = Experiment.parse_demo(Experiment.argument_parser(__doc__), __file__)
    model = Model(K=[[6e4, 0], [0, 6e4]], C=[[80, 0], [0, 80]], M=[[2, 0], [0, 2]])
    fl = UnbalanceLoad((0, 1), cosine=(8e-5, 0), sine=(0, 8e-5))
    fn = Rub((0, 1), g=1e-4, k=8e4, miu=0.7)

    # 扫过接触与脱离 / Continue past release to 1.5 times the free natural frequency.
    stop = 1.5 * sqrt(model.K[0, 0].item() / model.M[0, 0].item())
    config = HBConfig(harmonics=6, samples=4096, derivatives=args.derivatives)
    with Experiment.profile(args.profile) as timer:
        problem = HarmonicBalance(model, fl, fn, config, timing_hook=timer)
        sweep = FrequencySweep(
            start=tau, probe=2 * tau, stop=stop, weight_w=1e-6, max_iter=11
        ).solve(problem)

    Display.plot_sweep(
        sweep, path=args.output / "result_rub.svg", envelope=True, show=not args.no_show
    )


if __name__ == "__main__":
    main()
