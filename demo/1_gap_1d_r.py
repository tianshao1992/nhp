"""单侧间隙的共振轨迹 / First-harmonic peaks versus unilateral stiffness."""

from math import isfinite

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver
from nhp.analysis.resonance import check_maximum, decade_peaks, resonance_response
from nhp.forces import Gap
from nhp.models.peaks import stiffness_peaks
from nhp.tools import Display, Experiment
from nhp.tools.Results import save_peaks, save_resonance


def make_problem(derivatives="ad", *, timing_hook=None):
    model = Model(K=40, C=0.4, M=1)
    fl = HarmonicLoad((0,), sine=100)
    fn = Gap((0,), g=10, k=1, integration="event")
    config = HBConfig(harmonics=3, samples=512, derivatives=derivatives)
    return HarmonicBalance(model, fl, fn, config, timing_hook=timing_hook)


def main():
    parser = Experiment.argument_parser(__doc__)
    parser.add_argument("--max-stiffness", type=float, default=2e6, help="刚度终点 / final k")
    parser.add_argument("--peaks-only", action="store_true", help="只算峰值轨迹，跳过两侧扫频")
    args = Experiment.parse_demo(parser, __file__)
    if not isfinite(args.max_stiffness) or args.max_stiffness < 1:
        parser.error("--max-stiffness must be finite and at least 1")

    with Experiment.profile(args.profile) as timer:
        problem = make_problem(args.derivatives, timing_hook=timer)
        newton = NewtonSolver(problem, max_iter=24, max_err=1e-10)
        points = stiffness_peaks(problem, newton, args.max_stiffness)
        points, cases = decade_peaks(points, newton, "k")

        # A₁ 是基频幅值，波形峰值含所有谐波。 / max|x| includes every retained harmonic.
        reported = cases if cases[-1] is points[-1] else [*cases, points[-1]]
        for point in reported:
            check_maximum(newton, "k", point)
            waveform = problem.aft.freq_time(point.coefficients)
            print(
                f"k={point.parameter:.9g}  omega={point.frequency.item():.9g}  "
                f"A1={point.amplitude:.9g}  sampled max|x|={waveform.abs().max().item():.9g}"
            )
        balance = max(point.info.residual_norm for point in points)
        scaled = max(point.info.scaled_residual for point in points)
        print(
            f"Accepted points={len(points)}  maximum balance residual={balance:.3e}  "
            f"maximum scaled residual={scaled:.3e}"
        )

        save_peaks(points, args.output / "peaks.csv", "k")
        if not args.peaks_only:
            response = resonance_response(problem, "k", points, cases)
            save_resonance(response, args.output / "frequency_response.csv", "k")
            Display.plot_resonance(
                response,
                "k",
                path=args.output / "resonance.png",
                close=args.no_show,
                force_label="Unilateral spring force",
            )
    if not args.no_show and not args.peaks_only:
        Display.show()


if __name__ == "__main__":
    main()
