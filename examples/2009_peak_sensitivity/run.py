"""2009 journal extension. Verify signed-peak sensitivities near a Duffing fold."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.peak_support import cubic_peak, figure, peak_sensitivity, save, waveform

OUTPUT = Path(__file__).with_name("results")


def sensitivity(k, harmonics, relative_step=1e-3):
    p, w, q, r = cubic_peak(k, harmonics)
    implicit = peak_sensitivity(p, w, q, "k")
    h = relative_step * k
    low, wl, ql, _ = cubic_peak(k - h, harmonics)
    high, wh, qh, _ = cubic_peak(k + h, harmonics)
    return dict(
        H=harmonics,
        k=k,
        omega=w,
        max_x=waveform(p, q),
        residual=r,
        **implicit,
        step=h,
        fd_w=(wh - wl) / (2 * h),
        fd_x=(waveform(high, qh) - waveform(low, ql)) / (2 * h),
        exact_H1_dw=0.75 * 31.25**2 / (2 * np.sqrt(40 + 0.75 * k * 31.25**2))
        if harmonics == 1
        else None,
        exact_H1_dx=0 if harmonics == 1 else None,
    )


def main():
    rows = []
    fig, ax = plt.subplots(2, 2, figsize=(11, 6), layout="constrained", sharex=True)
    ks = np.unique(np.r_[np.geomspace(0.01, 30, 14), 0.1, 1, 3, 10])
    for order in (1, 10):
        data = [sensitivity(k, order) for k in ks]
        rows.extend(data)
        for i, (key, label) in enumerate(
            [
                ("omega", "Peak frequency (rad/s)"),
                ("max_x", "Signed maximum"),
                ("domega_dp", "Frequency sensitivity"),
                ("dpeak_dp", "Amplitude sensitivity"),
            ]
        ):
            axis = ax.flat[i]
            color = axis.semilogx(ks, [r[key] for r in data], label=f"H={order}")[0].get_color()
            axis.set(xlabel="Cubic stiffness", title=label)
            if i >= 2:
                fd = "fd_w" if i == 2 else "fd_x"
                axis.scatter(
                    ks,
                    [r[fd] for r in data],
                    s=12,
                    marker="x",
                    color=color,
                    label=f"Re-solve, H={order}",
                )
    ax[1, 0].set_yscale("log")
    ax[1, 1].set_yscale("symlog", linthresh=1e-5)
    fig.suptitle("Waveform peak sensitivity   /   Method check on the 2006 oscillator")
    save(OUTPUT, "peak_sensitivity", rows)
    figure(OUTPUT, "peak_sensitivity", fig)
    print(len(rows), rows[-1], flush=True)


if __name__ == "__main__":
    main()
