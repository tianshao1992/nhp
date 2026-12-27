"""合成阶次试验 / Blind to amplitude and phase, with a known shaft angle. No rig data."""

from math import tau

import numpy as np

from papers.output import plot, save, table
from papers.waves import BLADES, response, ring

PAPER = "2009_rotating_rig"


def estimate(angle, eo, signals):
    """同时拟合偏置、目标阶次和二倍频 / Fit a − i b to real channels sampled at known angles."""
    p = eo * np.asarray(angle)
    basis = np.column_stack((np.ones_like(p), np.cos(p), np.sin(p), np.cos(2 * p), np.sin(2 * p)))
    coeff, _, rank, _ = np.linalg.lstsq(basis, signals, rcond=1e-10)
    if rank < 5:
        raise ValueError("insufficient independent shaft angles for DC, EO and 2EO")
    return coeff[1] - 1j * coeff[2]


def replay(frequency, eo, phasors, rng):
    """准稳态信号合成 / Modulate shaft phase only, holding each FE phasor constant."""
    shaft = frequency / abs(eo)
    time = np.arange(4 * 64) / (64 * shaft)
    clock = tau * shaft * time
    angle = clock + 0.06 * np.sin(clock)
    scale = abs(phasors)
    wave = np.exp(1j * eo * angle[:, None])
    noise = rng.normal(size=(len(time), len(scale)))
    signals = (wave * phasors).real + scale * (0.05 + 0.1 * (wave**2).real + 0.01 * noise)
    return estimate(clock, eo, signals), estimate(angle, eo, signals)


def main():
    hz = np.arange(2640, 2731)
    rng = np.random.default_rng(2009)
    rows, peaks = [], []
    fig, axes = plot(2, 2)
    fig.suptitle("H8 disc   /   Synthetic measurements only, 6% shaft-speed ripple")
    traces = {eo: [] for eo in (7, 5)}
    for f in hz:
        g = ring(f)
        for eo in traces:
            q, strain = response(g, f, eo)
            nominal, tracked = replay(f, eo, np.r_[q, strain], rng)
            traces[eo].append([abs(q), abs(nominal[:8]), abs(tracked[:8])])
            rows.extend(
                dict(
                    eo=eo,
                    shaft_Hz=f / eo,
                    rpm=60 * f / eo,
                    excitation_Hz=f,
                    blade=j + 1,
                    model_um=abs(q[j]),
                    clock_um=abs(nominal[j]),
                    tracked_um=abs(tracked[j]),
                    model_microstrain=abs(strain[j]),
                    tracked_microstrain=abs(tracked[8 + j]),
                    relative_clock=abs(nominal[j] / q[j] - 1),
                    relative_tracked=abs(tracked[j] / q[j] - 1),
                    relative_gauge=abs(tracked[8 + j] / strain[j] - 1),
                )
                for j in BLADES
            )
    for eo, (envelope, peak) in zip(traces, axes):
        for channel, values in zip(
            ("FE", "Mean rpm", "Known angle"), np.transpose(traces[eo], (1, 0, 2))
        ):
            idx = values.argmax(axis=0)
            amp = values[idx, BLADES]
            if np.any((idx == 0) | (idx == len(hz) - 1)):
                raise ArithmeticError("a response maximum is on the scan boundary")
            peaks.extend(
                dict(
                    eo=eo,
                    channel=channel,
                    blade=j + 1,
                    excitation_Hz=hz[i],
                    shaft_Hz=hz[i] / eo,
                    axial_um=amp[j],
                )
                for j, i in enumerate(idx)
            )
            marker = "o" if channel == "Known angle" else ""
            style = "none" if marker else "-"
            envelope.plot(
                hz / eo,
                values.max(axis=1),
                marker=marker,
                mfc="none",
                ms=4,
                ls=style,
                markevery=4,
                label=channel,
            )
            peak.plot(BLADES + 1, hz[idx], ls=style, marker=marker, mfc="none", label=channel)
        envelope.set(
            title=f"{eo} EO   /   Largest of eight blades",
            xlabel="Mean shaft frequency (Hz)",
            ylabel="Axial amplitude (µm)",
        )
        envelope.legend(frameon=False)
        peak.set(title=f"{eo} EO   /   Per-blade maximum", xlabel="Blade", ylabel="Excitation (Hz)")
    table(PAPER, "rig", rows)
    table(PAPER, "peaks", peaks)
    save(PAPER, "rig", fig)


if __name__ == "__main__":
    main()
