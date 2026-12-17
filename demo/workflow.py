"""从物理矩阵到频响与选做分析 / Two-DOF gap oscillator, with optional analyses."""

from nhp import (
    FrequencySweep,
    HarmonicBalance,
    HarmonicLoad,
    HBConfig,
    Model,
    ParameterGrid,
    ParameterSweep,
    PeakTrack,
    Sensitivity,
    Stability,
)
from nhp.forces import Gap
from nhp.tools import Display, Experiment
from nhp.tools.Results import save_mat, save_peaks


def build(derivatives="analytic", *, timing_hook=None):
    model = Model(K=[[40, -4], [-4, 80]], C=[[0.4, 0], [0, 0.6]], M=[[1, 0], [0, 1]])
    fl = HarmonicLoad((0,), sine=10)
    fn = Gap((0,), g=1, k=2, integration="event")
    config = HBConfig(harmonics=3, samples=256, derivatives=derivatives)
    return HarmonicBalance(model, fl, fn, config, timing_hook=timing_hook)


def main():
    parser = Experiment.argument_parser(__doc__)
    args = Experiment.parse_demo(parser, __file__)
    with Experiment.profile(args.profile) as timer:
        # 基本任务到这里就能返回频响 / Only the first three lines are needed for an FRF.
        problem = build(args.derivatives, timing_hook=timer)
        sweep = FrequencySweep(start=4, stop=8, arc_len=0.15, endpoints=True)
        curve = sweep.solve(problem)
        if curve.failure:
            raise RuntimeError(curve.failure)

        # 由扫频选初值，再联立求解驻值条件 / Refine the sampled maximum.
        i = curve.harmonic_amplitude().argmax()
        track = PeakTrack("k", start=2, stop=4, frequency=curve.values[i], arc_len=0.5)
        peaks = track.solve(problem, coefficients=curve.coefficients[i])
        for point in (peaks[0], peaks[-1]):
            print(
                f"k={point.parameter:g}  ω*={point.frequency.item():.8f}  A₁={point.amplitude:.8f}"
            )

        # 同一条支上选点分析 / Reuse accepted steps, including the point near resonance.
        steps = [0, i, -1]
        modes = Stability().solve(problem, curve, indices=steps)
        derivatives = Sensitivity(("k", "g"), second_order=True).solve(
            problem, curve, indices=steps
        )
        print("Hill", modes.status, modes.growth)
        print("∂a₀/∂k", derivatives.gradient["k"][:, 0, 0])

        # 固定 ω 连续扫 k，另建独立的 (g,k) 组合 / Continuation vs independent cases.
        path = ParameterSweep("k", frequency=6.4, start=2, probe=2.1, stop=4, endpoints=True).solve(
            problem
        )
        if path.failure:
            raise RuntimeError(path.failure)
        print("k range", path.values[[0, -1]], "points", len(path.values))
        grid = ParameterGrid(g=[1, 1.5], k=[2, 4])
        cases = list(grid.solve(problem, sweep))
        for params, result in cases:
            if result.failure:
                raise RuntimeError(result.failure)
            print(params, len(result.values))

    save_peaks(peaks, args.output / "peaks.csv", "k")
    save_mat(curve, args.output / "response.mat")
    Display.plot_workflow(
        curve, cases, peaks, path=args.output / "workflow.png", show=not args.no_show
    )


if __name__ == "__main__":
    main()
