"""参考柔度修正能否恢复峰频？Run with python -m research.interface_reduction.run."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from nhp.tools.Results import write_csv

from .interface import peak, responses

OUT = Path(__file__).parent / "results"
STYLES = {
    "full": ("Full model", "#153851", "-"),
    "modal": ("Five modes", "#8A6796", "-"),
    "constant": ("Value matched", "#BF531C", "--"),
    "linear": ("Value + slope", "#007D76", ":"),
}


def main():
    frequencies = np.linspace(6.0, 6.8, 321)
    methods = responses(reference=frequencies[0])
    # 频率网格只绘图，峰频另解驻值条件 / The grid does not determine the peak.
    samples = {
        name: np.array([solve(f) for f in frequencies]).transpose(1, 0, 2)
        for name, solve in methods.items()
    }
    maxima = {name: peak(solve) for name, solve in methods.items()}
    full_hz, full_dx = maxima["full"][0], samples["full"][1, :, 0]
    peaks, curves = [], []
    fig = Figure(figsize=(10.4, 4.2), layout="constrained")
    a, b = fig.subplots(1, 2)
    for name, (x, dx) in samples.items():
        hz, amplitude = maxima[name]
        error = np.abs((dx[:, 0] - full_dx) / full_dx)
        peaks.append(
            dict(
                method=name,
                peak_Hz=hz,
                shift_mHz=1000 * (hz - full_hz),
                amplitude_mm=1000 * amplitude,
                slope_relative_error_at_6Hz=error[0],
            )
        )
        for f, (tip, t1, t2), e in zip(frequencies, np.abs(x), error, strict=True):
            curves.append(
                dict(method=name, Hz=f, tip_mm=1000 * tip, T1_N=t1, T2_N=t2, slope_relative_error=e)
            )
        label, color, style = STYLES[name]
        a.plot(frequencies, 1000 * abs(x[:, 0]), style, c=color, label=label, lw=2)
        a.scatter(hz, 1000 * amplitude, edgecolor=color, facecolor="white", zorder=4)
        if name != "full":
            b.semilogy(frequencies, 100 * error, style, c=color, label=label, lw=2)
        print(f"{name:>8}  {hz:.8f} Hz  {amplitude * 1000:.5f} mm")
    a.set(title="A    Tip response and stationary peaks", ylabel="Amplitude (mm)")
    b.set(title="B    Complex tip derivative vs. full model", ylabel="Relative error (%)")
    b.set_ylim(bottom=1e-5)
    for ax in (a, b):
        ax.set_xlabel("Frequency (Hz)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=9)
    write_csv(OUT / "peaks.csv", peaks)
    write_csv(OUT / "response.csv", curves)
    fig.savefig(OUT / "figure.png", dpi=165)


if __name__ == "__main__":
    main()
