"""40 自由度转子不同位置碰摩 / Sweep six contact locations on a 40-DOF rotor."""

from math import tau
from pathlib import Path

from nhp import FrequencySweep, HarmonicBalance, HBConfig, UnbalanceLoad
from nhp.forces import Rub
from nhp.models.rotor import RotorModel, load_rotor_matrices
from nhp.tools import Display, Experiment
from nhp.tools.Results import save_mat


def main():
    parser = Experiment.argument_parser(__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "matlab.mat",
        help="转子矩阵 / MATLAB v7.3 rotor matrices",
    )
    args = Experiment.parse_demo(parser, __file__)
    output = args.output
    matrices = load_rotor_matrices(args.model)
    if any(matrix.shape != (40, 40) for matrix in matrices):
        parser.error("--model 需要六个 40 × 40 矩阵")
    model = RotorModel(*matrices)
    u = 7.0711e-4
    fl = UnbalanceLoad((14, 15), cosine=(u, u), sine=(-u, u))
    config = HBConfig(harmonics=5, samples=1024, derivatives=args.derivatives)
    scan = FrequencySweep(
        start=5 * tau,
        probe=6 * tau,
        stop=1000,
        lower_limit=0.5,
        weight_w=1e-5,
        max_iter=11,
    )

    sweeps = []
    with Experiment.profile(args.profile) as timer:
        # 固定激励位置，仅移动接触点 / Move contact, keeping the forcing DOFs fixed.
        for i in range(10, 21, 2):
            dofs = (i, i + 1)
            fn = Rub(dofs, g=1e-4, k=1e7, miu=0.1)
            problem = HarmonicBalance(model, fl, fn, config, timing_hook=timer)
            sweep = scan.solve(problem)
            save_mat(sweep, output / f"mat_{dofs}.mat")
            sweeps.append((f"DOF = {dofs}", sweep))

    Display.plot_sweeps(sweeps, path=output / "result_rubs.svg", close=args.no_show)
    labels = [(f"Local displacement {j}", f"Local force {j}") for j in (1, 2)]
    Display.plot_loops(sweeps, path=args.output / "loops.svg", labels=labels, show=not args.no_show)


if __name__ == "__main__":
    main()
