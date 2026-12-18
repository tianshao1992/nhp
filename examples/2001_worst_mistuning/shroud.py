"""穷举预压排列 / Worst of 70 joint assignments on a tuned eight-blade ring.

Each result covers one fixed frequency and the HB solution reached from the
uniform-preload seed. No blade matrix changes, frequency search or stability test.
"""

from itertools import combinations

import numpy as np

from examples.shroud.mistuning import Ring, kernels

PAPER = "2001_worst_mistuning"
MEAN = 0.5
DEVIATION = 0.05


def patterns():
    """仅合并循环移位 / Keep mirror images distinct unless related by rotation."""
    for high in combinations(range(8), 4):
        code = "".join("H" if j in high else "L" for j in range(8))
        rotations = {code[s:] + code[:s] for s in range(8)}
        if code == min(rotations):
            yield code, len(rotations)


def leaders(values):
    """1-based blade numbers, including ties at 1e-9 absolute ratio tolerance."""
    idx = np.flatnonzero(values.max() - values <= 1e-9)
    return " ".join(str(i + 1) for i in idx)


def evaluate(hz, kernel):
    """对全部叶片先线性化再取最大 / Differentiate blade amplitudes before maximizing."""
    ring = Ring(kernel)
    tuned = ring.solve(np.full(8, MEAN))
    reference = tuned.amplitude.mean()
    np.testing.assert_allclose(tuned.amplitude, reference, atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        tuned.sensitivity, np.roll(tuned.sensitivity, (1, 1), axis=(0, 1)), atol=1e-9
    )
    groups, blades = [], []
    for code, count in patterns():
        delta = DEVIATION * np.array([1.0 if c == "H" else -1.0 for c in code])
        linear = tuned.amplitude + tuned.sensitivity @ delta
        state = ring.solve(MEAN + delta, tuned.q)

        # EO4: 一片移位伴随半周期相移 / q'_j,h = (-1)^h q_(j-1),h.
        other = ring.solve(MEAN + np.roll(delta, 1), tuned.q)
        expected = np.roll(state.q, 1, axis=0) * ((-1.0) ** np.arange(len(kernel)))[:, None, None]
        rotation_error = max(
            np.max(abs(other.q - expected)),
            np.max(abs(other.amplitude - np.roll(state.amplitude, 1))),
        )
        if not rotation_error < 1e-8:
            raise ArithmeticError(f"rotation check failed for {code}")

        estimate, ratio = linear / reference, state.amplitude / reference
        base = dict(
            frequency_Hz=hz, H=len(kernel) - 1, pattern=code, rotations=count, tuned_um=reference
        )
        groups.append(
            dict(
                **base,
                linear_ratio=estimate.max(),
                linear_blades=leaders(estimate),
                direct_ratio=ratio.max(),
                direct_blades=leaders(ratio),
                max_um=state.amplitude.max(),
                rotation_error_um=rotation_error,
                residual_um=max(state.residual, other.residual),
            )
        )
        for j in range(8):
            blades.append(
                dict(
                    **base,
                    blade=j + 1,
                    preload_N=MEAN + delta[j],
                    linear_um=linear[j],
                    direct_um=state.amplitude[j],
                    linear_ratio=estimate[j],
                    direct_ratio=ratio[j],
                )
            )
    return groups, blades


def main():
    from examples.shroud.output import COLORS, plot, save, table

    groups, blades = [], []
    fig, axes = plot(2, 2, width=12)
    fig.suptitle(
        "EO4   /   Four high (H = 0.55 N) and four low (L = 0.45 N) joint preloads   /   3 harmonics"
    )
    for col, hz in enumerate((2700, 2800)):
        kernel = kernels(hz, 5)
        for order in (3, 5):
            rows, detail = evaluate(hz, kernel[: order + 1])
            groups.extend(rows)
            blades.extend(detail)
            worst = max(rows, key=lambda row: row["direct_ratio"])
            prediction = max(rows, key=lambda row: row["linear_ratio"])
            print(
                f"{hz} Hz, H={order}: {worst['pattern']}, blades {worst['direct_blades']}, "
                f"direct ratio {worst['direct_ratio']:.8f}, "
                f"predicted {prediction['pattern']}, blades {prediction['linear_blades']}, "
                f"ratio {prediction['linear_ratio']:.8f}"
            )

        # 主图为三阶，五阶结果另存核查 / H=5 is an independent truncation check in the tables.
        top, bottom = axes[:, col]
        rows = [r for r in groups if r["frequency_Hz"] == hz and r["H"] == 3]
        rows.sort(key=lambda r: r["direct_ratio"])
        worst = rows[-1]
        selected = [
            b
            for b in blades
            if b["frequency_Hz"] == hz and b["H"] == 3 and b["pattern"] == worst["pattern"]
        ]
        for key, label, style, color in [
            ("direct_ratio", "HB", "o", COLORS[0]),
            ("linear_ratio", "Tangent", "x", COLORS[1]),
        ]:
            top.plot(
                [100 * (r[key] - 1) for r in rows],
                np.arange(len(rows)),
                style,
                color=color,
                label=label,
                markersize=7,
            )
            bottom.plot(
                np.arange(1, 9),
                [100 * (r[key] - 1) for r in selected],
                style + "-",
                color=color,
                label=label,
                markersize=7,
                lw=1.2,
            )
        top.set(
            yticks=np.arange(10),
            yticklabels=[r["pattern"] for r in rows],
            xlabel="Maximum blade amplitude gain (%)",
            title=f"{hz} Hz   /   10 rotation classes",
        )
        top.legend(frameon=False, loc="center left")
        bottom.axhline(0, ls="--", color="#777", lw=0.8)
        bottom.set(
            xticks=np.arange(1, 9),
            xticklabels=[f"{i + 1}\n{v}" for i, v in enumerate(worst["pattern"])],
            xlabel="Blade and following joint",
            ylabel="Change from tuned amplitude (%)",
            title=f"{hz} Hz   /   Worst representative   {worst['pattern']}",
        )
    table(PAPER, "worst", groups)
    table(PAPER, "worst_blades", blades)
    save(PAPER, "worst", fig)


if __name__ == "__main__":
    main()
