"""周期法向载荷下的摩擦 / Prescribed normal load N = max(n₀ + a₀ sin θ, 0)."""

from math import tau

from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Friction
from nhp.tools import Display, Experiment


def main():
    args = Experiment.parse_demo(Experiment.argument_parser(__doc__, integration="aft"), __file__)
    model = Model(K=40, C=0.4, M=1)
    fl = HarmonicLoad((0,), sine=100)
    config = HBConfig(harmonics=4, samples=1024, derivatives=args.derivatives)
    scan = FrequencySweep(start=4.2 * tau, probe=4.1 * tau)

    sweeps = []
    with Experiment.profile(args.profile) as timer:
        for amplitude in (400, 800, 3200):
            fn = Friction(
                (0,), kx=30, ky=0, n0=300, mu=0.3, a0=amplitude, integration=args.integration
            )
            problem = HarmonicBalance(model, fl, fn, config, timing_hook=timer)
            sweep = scan.solve(problem)
            sweeps.append((f"a0 = {amplitude}", sweep))

    Display.plot_sweeps(sweeps, path=args.output / "result_friction_1d.svg", close=args.no_show)
    Display.plot_loops(sweeps, path=args.output / "loops.svg", show=not args.no_show)


if __name__ == "__main__":
    main()
