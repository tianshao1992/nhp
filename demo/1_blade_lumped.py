"""四叶片环随预载的频响 / Blade assembly with friction at eight preloads."""

from math import pi, tau

from nhp import FrequencySweep, HarmonicBalance, HBConfig, Model, ParameterGrid
from nhp.models.blade import BladeFriction, blade_load, get_KCM
from nhp.tools import Display, Experiment
from nhp.tools.Results import save_mat

PRELOADS = (-10, 0, 10, 15, 20, 30, 50, 100)


def build(derivatives, *, timing_hook=None):
    blades = 4
    K, C, M = get_KCM(blades)
    model = Model(K=K, C=C, M=M)
    dofs = tuple(4 * i + j for i in range(blades) for j in (0, 1))
    fl = blade_load(dofs, blades=blades, nodal_diameter=1, amplitude=1)
    fn = BladeFriction(dofs, kx=1, ky=2, n0=10, mu=0.3, af=pi / 4, Nb=blades)
    config = HBConfig(harmonics=4, samples=512, derivatives=derivatives)
    return HarmonicBalance(model, fl, fn, config, timing_hook=timing_hook)


def main():
    args = Experiment.parse_demo(Experiment.argument_parser(__doc__), __file__)
    output = args.output
    scan = FrequencySweep(start=tau, probe=0.99 * tau, max_iter=5)
    sweeps = {}
    with Experiment.profile(args.profile) as timer:
        problem = build(args.derivatives, timing_hook=timer)
        print("Natural frequencies (Hz)", problem.model.natural_frequencies())
        for params, sweep in ParameterGrid(n0=PRELOADS).solve(problem, scan):
            preload = params["n0"]
            save_mat(sweep, output / f"mat_n0_{preload}.mat")
            sweeps[preload] = sweep
            print(f"n0={preload}  points={len(sweep.values)}")

    Display.plot_blades(sweeps, output, show=not args.no_show)


if __name__ == "__main__":
    main()
