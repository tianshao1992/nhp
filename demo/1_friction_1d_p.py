"""恒频扫预载 / Continue normal preload at fixed excitation frequencies."""

from math import tau

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, ParameterSweep
from nhp.forces import Friction
from nhp.tools import Display, Experiment


def main():
    args = Experiment.parse_demo(Experiment.argument_parser(__doc__, integration="aft"), __file__)
    model = Model(K=40, C=0.4, M=1)
    fl = HarmonicLoad((0,), sine=100)
    fn = Friction((0,), kx=30, ky=0, n0=10, mu=0.3, a0=0, integration=args.integration)
    config = HBConfig(harmonics=3, samples=512, derivatives=args.derivatives)

    sweeps = []
    with Experiment.profile(args.profile) as timer:
        problem = HarmonicBalance(model, fl, fn, config, timing_hook=timer)
        # 保留原算例的重复工况 / Retain both runs at 2.5 Hz in their original order.
        for hz in (1, 2.5, 2, 2.5):
            sweep = ParameterSweep(
                name="n0", frequency=hz * tau, start=10, probe=60, stop=2000
            ).solve(problem)
            sweeps.append((f"ω = {hz * tau:.4g} rad/s", sweep))

    Display.plot_sweeps(
        sweeps,
        xlabel="Normal preload",
        path=args.output / "result_friction_p_1d.svg",
        close=args.no_show,
    )
    Display.plot_loops(sweeps, path=args.output / "loops.svg", show=not args.no_show)


if __name__ == "__main__":
    main()
