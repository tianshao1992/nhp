"""立方刚度扫参 / Frequency response with f = k x³."""

from math import sqrt, tau

from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Cubic
from nhp.tools import Display, Experiment
from nhp.tools.Results import save_mat


def main():
    args = Experiment.parse_demo(Experiment.argument_parser(__doc__), __file__)
    output = args.output
    model = Model(K=40, C=0.1 * sqrt(40), M=1)
    fl = HarmonicLoad((0,), sine=100)
    config = HBConfig(harmonics=7, samples=2048, derivatives=args.derivatives)
    scan = FrequencySweep(start=6.1 * tau, probe=6.2 * tau, weight_w=0.2, keep_history=True)

    sweeps = []
    with Experiment.profile(args.profile) as timer:
        for k in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000):
            fn = Cubic((0,), k=k)
            problem = HarmonicBalance(model, fl, fn, config, timing_hook=timer)
            sweep = scan.solve(problem)
            save_mat(sweep, output / f"mat_{k}.mat")
            sweep.history = None
            sweeps.append((f"k = {k}", sweep))
            print(f"k={k}  points={len(sweep.values)}")

    Display.plot_sweeps(
        sweeps,
        path=output / "result_cubic_1d.svg",
        ylabel="Sampled peak absolute displacement",
        show=not args.no_show,
        close=args.no_show,
    )


if __name__ == "__main__":
    main()
