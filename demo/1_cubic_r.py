"""立方弹簧的共振轨迹 / First-harmonic peaks versus cubic stiffness."""

from math import tau

from nhp import (
    ArcLengthSolver,
    HarmonicBalance,
    HarmonicLoad,
    HBConfig,
    Model,
    NewtonSolver,
    SolverError,
)
from nhp.analysis.resonance import iter_peaks, solve_peak
from nhp.forces import Cubic
from nhp.tools import Display, Experiment


def main():
    args = Experiment.parse_demo(Experiment.argument_parser(__doc__), __file__)
    model = Model(K=40, C=0.4, M=1)
    fl = HarmonicLoad((0,), sine=100)
    fn = Cubic((0,), k=0.0)
    config = HBConfig(harmonics=3, samples=512, derivatives=args.derivatives)
    with Experiment.profile(args.profile) as timer:
        problem = HarmonicBalance(model, fl, fn, config, timing_hook=timer)

        # 从线性解继续进入硬化支 / Follow d(A₁²/2)/dω = 0 from k = 0.
        newton = NewtonSolver(problem, max_iter=20)
        first = solve_peak(newton, "k", 0.0, tau)
        arc = ArcLengthSolver(problem, arc_len=1.0)
        frequencies, amplitudes = [], []
        try:
            for i, point in enumerate(iter_peaks(arc, "k", first, stop=2000)):
                waveform = problem.aft.freq_time(point.coefficients)
                frequencies.append(point.frequency.item())
                amplitudes.append(waveform.abs().max().item())
                print(f"{i} :   [{point.parameter:.8f}]   {amplitudes[-1]}")
        except SolverError as error:
            print(f"延拓停止，{error}")

    if frequencies:
        Display.plot_peak_track(
            frequencies, amplitudes, path=args.output / "peaks.svg", show=not args.no_show
        )


if __name__ == "__main__":
    main()
