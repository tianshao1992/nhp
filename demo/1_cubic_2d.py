"""两自由度立方耦合 / Softening cubic spring between two masses."""

from math import tau

from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import CoupledCubic
from nhp.tools import Display, Experiment


def main():
    args = Experiment.parse_demo(Experiment.argument_parser(__doc__), __file__)
    model = Model(
        K=[[2850, -850], [-850, 850]], C=[[1, -0.85], [-0.85, 0.85]], M=[[1, 0], [0, 0.75]]
    )
    print("Natural frequencies (Hz)", model.natural_frequencies())
    fl = HarmonicLoad((0,), cosine=5)
    fn = CoupledCubic((0, 1), k=[-1e5, -1e5])

    config = HBConfig(harmonics=7, samples=1024, derivatives=args.derivatives)
    with Experiment.profile(args.profile) as timer:
        problem = HarmonicBalance(model, fl, fn, config, timing_hook=timer)
        sweep = FrequencySweep(
            start=27 * tau, probe=26.9 * tau, stop=10, secant=True, max_err=1e-8
        ).solve(problem)

    Display.plot_convergence(
        sweep.values,
        sweep.amplitude.T,
        sweep.iterations,
        xscale="log",
        xlim=(10, 200),
        ylim=(1e-5, 1e2),
        path=args.output / "result_cubic_2d.svg",
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
