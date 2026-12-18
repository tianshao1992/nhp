"""恒法向预载下的摩擦共振轨迹 / Friction peaks versus constant normal preload."""

from math import isfinite

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver
from nhp.analysis.resonance import (
    check_maximum,
    decade_peaks,
    minimum_peak,
    resonance_response,
)
from nhp.forces import Friction
from nhp.models.peaks import preload_peaks
from nhp.tools import Display, Experiment
from nhp.tools.Results import save_peaks, save_resonance


def make_problem(harmonics, derivatives="ad", *, integration="event", timing_hook=None):
    model = Model(K=40, C=0.4, M=1)
    fl = HarmonicLoad((0,), sine=100)
    fn = Friction((0,), kx=30.0, ky=0.0, n0=0.0, mu=0.3, a0=0.0, integration=integration)
    config = HBConfig(harmonics=harmonics, samples=512, derivatives=derivatives)
    return HarmonicBalance(model, fl, fn, config, timing_hook=timing_hook)


def main():
    parser = Experiment.argument_parser(__doc__, integration="event")
    parser.add_argument("--max-preload", type=float, default=10000, help="预载终点 / final preload")
    parser.add_argument("--harmonics", type=int, default=2)
    parser.add_argument("--peaks-only", action="store_true", help="只算峰值轨迹，跳过两侧扫频")
    args = Experiment.parse_demo(parser, __file__)
    if not isfinite(args.max_preload) or args.max_preload < 20:
        parser.error("--max-preload 需为不小于 20 的有限值")
    if not 1 <= args.harmonics < 256:
        parser.error("--harmonics 需在 1–255 之间")

    with Experiment.profile(args.profile) as timer:
        problem = make_problem(
            args.harmonics, args.derivatives, integration=args.integration, timing_hook=timer
        )
        newton = NewtonSolver(problem, max_iter=30, max_err=1e-9)
        points = preload_peaks(problem, newton, args.max_preload, seeds=(10, 20))

        # 对频率取局部峰，再沿预载找最小值。 / Minimize the local peak over preload.
        best, refined = minimum_peak(points, newton, "n0")
        curvature = check_maximum(newton, "n0", best, dw=0.005)
        points, cases = decade_peaks(points, newton, "n0", optimum=best, include_end=True)
        for point in cases:
            check_maximum(newton, "n0", point)
            print(
                f"n0={point.parameter:.8g}  omega={point.frequency.item():.9g}  A1={point.amplitude:.9g}"
            )
        label = "峰值曲线最小值" if refined else "扫描内最小采样峰值"
        print(
            f"{label} n0={best.parameter:.8g}，ω={best.frequency.item():.9g} rad/s，"
            f"A1={best.amplitude:.9g}，固定预载频率曲率={curvature:.6g}"
        )
        final = points[-1]
        balance = max(point.info.residual_norm for point in points)
        print(
            f"H={args.harmonics}，{len(points)} 点，末端 n0={final.parameter:.8g}，"
            f"ω={final.frequency.item():.9g} rad/s，A1={final.amplitude:.9g}，最大平衡残差={balance:.3e}"
        )

        save_peaks(points, args.output / "peaks.csv", "n0")
        if not args.peaks_only:
            response = resonance_response(problem, "n0", points, cases)
            save_resonance(response, args.output / "frequency_response.csv", "n0")
            Display.plot_resonance(
                response,
                "n0",
                path=args.output / "resonance.png",
                close=args.no_show,
                force_label="Tangential force",
                parameter_label="Normal preload",
                optimum=(best.parameter, best.amplitude),
            )
    if not args.no_show and not args.peaks_only:
        Display.show()


if __name__ == "__main__":
    main()
