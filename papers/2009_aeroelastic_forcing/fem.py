"""正反行波与附加质量失谐 / A synthetic, frequency-dependent aerodynamic coupling."""

import numpy as np

from papers.output import plot, save, table
from papers.waves import BLADES, direct, response, ring

PAPER = "2009_aeroelastic_forcing"


def sweep(frequencies):
    # 共用全阶结构柔度 / Only the local impedance and drive change between load cases.
    cases = [(eo, aero, s) for eo in (3, -3) for aero in (False, True) for s in np.arange(5) / 4]
    amplitudes = {case: [] for case in cases}
    for hz in frequencies:
        g = ring(hz)
        for eo, aero, s in cases:
            q, _ = response(g, hz, eo, s, aero)
            amplitudes[eo, aero, s].append(abs(q))
    return {case: np.array(curve) for case, curve in amplitudes.items()}


def main():
    hz = np.arange(2640.0, 2730.5, 0.5)
    curves = sweep(hz)
    checks = []
    g = ring(2680)
    for eo in (3, -3):
        wave = response(g, 2680, eo)
        reference = direct(2680, eo)
        error = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(wave, reference)]
        if not max(error) < 1e-7:
            raise ArithmeticError("order synthesis and full-ring solve disagree")
        checks.append(dict(eo=eo, Hz=2680, relative_motion=error[0], relative_strain=error[1]))

    rows, peaks = [], []
    fig, ((positive, negative), (blades, ratio)) = plot(2, 2)
    fig.suptitle("H8 disc   /   Synthetic aerodynamic coupling, axial forcing 1 N per blade")
    for eo, ax in [(3, positive), (-3, negative)]:
        for aero in (False, True):
            tuned = curves[eo, aero, 0]
            np.testing.assert_allclose(tuned, np.broadcast_to(tuned[:, :1], tuned.shape), atol=1e-6)
            label = f"EO {eo:+d}, " + ("coupled" if aero else "dry")
            trend = []
            for s in np.arange(5) / 4:
                a = curves[eo, aero, s]
                amp = a.max(axis=0)
                i = a.argmax(axis=0)
                if np.any((i == 0) | (i == len(hz) - 1)):
                    raise ArithmeticError("a response maximum is on the scan boundary")
                trend.append(amp.max() / tuned.max())
                peaks.append(
                    dict(
                        eo=eo,
                        aero=aero,
                        scatter=s,
                        max_um=amp.max(),
                        blade=amp.argmax() + 1 if s else "all",
                        Hz=hz[i[amp.argmax()]],
                        ratio=trend[-1],
                        grid_change_um=amp.max() - a[::2].max(),
                    )
                )
                if s == 0.75:
                    blades.plot(BLADES + 1, amp, "o-", label=label)
            ratio.plot(np.arange(5) * 25, trend, "o-", label=label)
        tuned, changed = curves[eo, True, 0], curves[eo, True, 0.75]
        ax.plot(hz, changed, color="0.75", lw=0.8)
        ax.plot(hz, tuned[:, 0], "--", label="Tuned")
        ax.plot(hz, changed.max(axis=1), label="Mistuned envelope")
        ax.set(
            title=f"EO {eo:+d}   /   Coupled, mass scatter 75%",
            xlabel="Excitation (Hz)",
            ylabel="Axial amplitude (µm)",
        )
        ax.legend(frameon=False)
        rows.extend(
            dict(eo=eo, Hz=f, blade=j + 1, tuned_um=t[0], changed_um=a[j])
            for f, t, a in zip(hz, tuned, changed)
            for j in BLADES
        )
    blades.set(xlabel="Blade", ylabel="Band maximum (µm)", title="Mass scatter 75%")
    ratio.set(
        xlabel="Added mass scatter (%)",
        ylabel="Mistuned / tuned band maximum",
        title="Amplification relative to the same EO and coupling",
    )
    blades.legend(loc="center", bbox_to_anchor=(0.5, 0.36), frameon=False, fontsize=8, ncol=2)
    ratio.legend(frameon=False, fontsize=8, ncol=2)
    table(PAPER, "waves", rows)
    table(PAPER, "peaks", peaks)
    table(PAPER, "check", checks)
    save(PAPER, "waves", fig)


if __name__ == "__main__":
    main()
