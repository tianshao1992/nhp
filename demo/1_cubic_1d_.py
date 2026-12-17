"""立方振子迭代诊断 / Newton iterations and arclength retries."""

from math import tau

from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Cubic
from nhp.tools import Display, Experiment


def main():
    args = Experiment.parse_demo(Experiment.argument_parser(__doc__), __file__)
    model = Model(K=tau**2, C=0.1 * tau, M=1)
    fl = HarmonicLoad((0,), sine=100)
    fn = Cubic((0,), k=10000)

    config = HBConfig(harmonics=7, samples=1024, derivatives=args.derivatives)
    with Experiment.profile(args.profile) as timer:
        problem = HarmonicBalance(model, fl, fn, config, timing_hook=timer)
        # 两个初值都在曲线上 / Orient each step by the previous secant.
        scan = FrequencySweep(start=6 * tau, probe=5.9 * tau, secant=True, max_err=1e-8)
        sweep = scan.solve(problem)

    Display.plot_convergence(
        sweep.values,
        sweep.amplitude.T,
        sweep.iterations,
        path=args.output / "result_cubic_1d_k_10000.svg",
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
