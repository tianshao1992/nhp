"""切法向耦合摩擦 / Coupled contact with N = max(n₀ + kᵧ y, 0)."""

from math import tau

from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Friction
from nhp.tools import Display, Experiment
from nhp.tools.Results import save_mat


def main():
    args = Experiment.parse_demo(Experiment.argument_parser(__doc__, integration="aft"), __file__)
    output = args.output
    model = Model(K=[[40, 0], [0, 80]], C=[[0.4, 0], [0, 0.4]], M=[[1, 0], [0, 1]])
    fl = HarmonicLoad((0, 1), sine=100)
    config = HBConfig(harmonics=6, samples=512, derivatives=args.derivatives)
    scan = FrequencySweep(
        start=10.2 * tau,
        probe=10.1 * tau,
        newton_options=dict(max_iter=10),
        max_points=10000,
    )

    sweeps = []
    with Experiment.profile(args.profile) as timer:
        for kx in (10, 20, 30, 50, 100, 200, 500, 1000):
            fn = Friction((0, 1), kx=kx, ky=40, n0=300, mu=0.3, integration=args.integration)
            problem = HarmonicBalance(model, fl, fn, config, timing_hook=timer)
            sweep = scan.solve(problem)
            save_mat(sweep, output / f"mat_kx_{kx}.mat")
            sweeps.append((f"kx = {kx}", sweep))

    Display.plot_friction_2d(sweeps, output, show=not args.no_show)


if __name__ == "__main__":
    main()
