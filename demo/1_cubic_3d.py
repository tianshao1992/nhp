"""三自由度双侧间隙，H = 4 / Symmetric stops with 4 harmonics."""

from math import tau

from nhp import FrequencySweep
from nhp.models.three_dof import double_gap_problem
from nhp.tools import Display, Experiment


def main():
    args = Experiment.parse_demo(Experiment.argument_parser(__doc__), __file__)
    with Experiment.profile(args.profile) as timer:
        problem = double_gap_problem(
            harmonics=4, samples=1024, derivatives=args.derivatives, timing_hook=timer
        )
        print("Natural frequencies (Hz)", problem.model.natural_frequencies())
        sweep = FrequencySweep(start=20 * tau, probe=20.2 * tau, weight_w=1e-3).solve(problem)

    Display.plot_sweep(sweep, path=args.output / "result_gap.svg", show=not args.no_show)


if __name__ == "__main__":
    main()
