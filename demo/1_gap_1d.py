"""单侧间隙的刚度扫参 / Frequency response of a unilateral spring."""

from math import isfinite, tau

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Gap
from nhp.tools import Display, Experiment
from nhp.tools.Results import gap_records, write_csv


def frequency_response(
    model,
    fl,
    stiffness,
    integration,
    samples=1024,
    *,
    harmonics=4,
    derivatives="ad",
    timing_hook=None,
):
    fn = Gap((0,), g=10, k=stiffness, integration=integration)
    config = HBConfig(harmonics=harmonics, samples=samples, derivatives=derivatives)
    problem = HarmonicBalance(model, fl, fn, config, timing_hook=timing_hook)
    # 接触支用 (X/4, ω/6) 量度弧长 / Scale displacement and frequency separately.
    if integration == "event":
        options = dict(
            arc_len=0.03,
            weight=1 / 4,
            weight_w=1 / 6,
            min_step=2e-12,
            max_step=35,
            max_iter=24,
            max_err=1e-9,
        )
    else:
        options = dict(probe=5.1 * tau)
    return gap_records(
        problem, start=4 * tau, stop=0.5, newton_options=dict(max_iter=30, max_err=1e-9), **options
    )


def main():
    parser = Experiment.argument_parser(__doc__, integration="event")
    parser.add_argument(
        "--stiffness", type=float, nargs="+", default=[10.0**i for i in range(1, 9)]
    )
    parser.add_argument("--harmonics", type=int, default=4)
    args = Experiment.parse_demo(parser, __file__)
    if not 1 <= args.harmonics < 512:
        parser.error("--harmonics 需在 1 至 511 之间")
    if any(not isfinite(k) or k <= 0 for k in args.stiffness):
        parser.error("--stiffness 需为正有限值")

    model = Model(K=40, C=0.4, M=1)
    fl = HarmonicLoad((0,), sine=100)
    branches, status = [], []
    with Experiment.profile(args.profile) as timer:
        for k in args.stiffness:
            rows, reason = frequency_response(
                model,
                fl,
                k,
                args.integration,
                harmonics=args.harmonics,
                derivatives=args.derivatives,
                timing_hook=timer,
            )
            branches.append(rows)
            residual = max(row["residual_inf"] for row in rows)
            end = rows[-1]["omega_rad_s"]
            status.append(
                dict(
                    stiffness=k,
                    points=len(rows),
                    end_omega=end,
                    max_residual=residual,
                    reason=reason,
                )
            )
            print(
                f"k={k:.0e}  points={len(rows)}  ω={end:.9g}  ‖R‖∞={residual:.3e}  {reason}",
                flush=True,
            )

    write_csv(args.output / "frequency_response.csv", [row for rows in branches for row in rows])
    write_csv(args.output / "sweep_status.csv", status)
    Display.plot_gap(
        branches,
        integration=args.integration,
        harmonics=args.harmonics,
        path=args.output / "frequency_response.png",
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
