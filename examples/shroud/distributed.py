"""比较一个等效接头与 16 点叶冠 / Two-tangent EO4 check, without crystal mistuning."""

import csv
from dataclasses import dataclass
from math import pi, tau
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from research.blade_contact.jenkins import Law, project
from research.shroud.run import shroud_map

from .model import ALPHA, BETA, geometry

OUT = Path(__file__).resolve().parents[1] / "2019_anisotropic_response/results/shroud"


def _phasors(q):
    """[DC, a1, b1, ...] → [DC, a1-i b1, ...], angular harmonics first."""
    return np.concatenate([q[..., :1], q[..., 1::2] - 1j * q[..., 2::2]], axis=-1).transpose(
        2, 0, 1
    )


def _pairs(q):
    h, n = q.shape
    out = np.empty((n, 2 * h - 1))
    out[:, 0] = q[0].real
    out[:, 1::2], out[:, 2::2] = q[1:].real.T, -q[1:].imag.T
    return out.reshape(-1, 3, 2 * h - 1)


@dataclass
class HarmonicMap:
    omega: float
    z: object
    c: object
    b: np.ndarray
    load: np.ndarray
    axial: np.ndarray
    response: np.ndarray


def maps(hz, order=3):
    """全阶稀疏解 / EO4 in eight sectors gives opposite faces at odd h, in phase at even h."""
    x, _, _, fe, t0, t1, crown, weights = geometry()
    weight = np.zeros((len(x), 1))
    for side in crown:
        weight[side] = weights[:, None] / 2
    terms = []
    for h in range(order + 1):
        w = tau * hz * h
        t = t0 + (-1) ** h * t1
        b = (shroud_map(len(x), crown, pi * (h % 2)).real @ t).toarray()
        m, k = (t.T @ a @ t for a in (fe.M, fe.K))
        c = ALPHA * m + BETA * k
        z = k - w * w * m + 1j * w * c
        force = t.T @ (weight * [0.4, 0, 1]).ravel() * (h == 1)
        axial = t.T @ (weight * [0, 0, 1]).ravel()
        response = splu(z.tocsc()).solve(np.column_stack([force, b.T]))
        terms.append(HarmonicMap(w, z, c, b, force, axial, response))
    return terms, weights


def _anderson(f, q):
    """Anderson mixing of recent residuals with rank-revealing least squares."""
    points, residuals = [], []
    for _ in range(75):
        r = f(q)
        if np.max(np.abs(r)) < 1e-9:
            return q
        x = q + r
        if points:
            dr = np.array(residuals) - r.ravel()
            c = np.linalg.lstsq(dr.T, -r.ravel(), rcond=1e-9)[0]
            q = x + (c @ (np.array(points) - x.ravel())).reshape(q.shape)
        else:
            q = x
        residuals = residuals[-6:] + [r.ravel()]
        points = points[-6:] + [x.ravel()]
    raise RuntimeError(f"No convergence, last residual {np.max(abs(r)):.3g} um")


def solve(terms, area, law, *, lumped=False):
    """一组柔度供两种离散使用 / Use identical FE states and loads in both comparisons."""
    area = np.asarray(area)
    if not np.all(area > 0) or not np.isclose(np.sum(area), 1) or len(terms) < 2:
        raise ValueError("Need positive nodal area fractions summing to one and H >= 1")
    # Lᵀ averages motion and L distributes the reaction. Both preserve virtual work.
    lift = np.kron(area[:, None], np.eye(3)) if lumped else np.eye(3 * len(area))
    weights = np.ones(1) if lumped else area
    # q0 and G in µm and µm/N at each harmonic. ΔN = N - preload.
    response = np.array([lift.T @ (m.b @ m.response) for m in terms]) * 1e6
    q0, g = response[:, :, 0], response[:, :, 1:] @ lift
    stiffness = np.array([law.kn, law.kt, law.kt])[:, None]

    # Both stiffnesses and preload scale with area. The homogeneous return map
    # allows one common law per unit area fraction before restoring nodal forces.
    def contact(q):
        force, opened, slip, defect = project(q * stiffness, law)
        return force * weights[:, None, None], opened, slip, defect

    def residual(q):
        force = contact(q)[0]
        fh = _phasors(force).reshape(len(terms), -1)
        return _pairs(q0 - (g @ fh[..., None])[..., 0]) - q

    # Assume all points stick for the first guess. Use the true law for every residual.
    k = np.kron(weights, stiffness.ravel())
    locked = np.eye(len(k)) + g * k
    seed = _pairs(np.linalg.solve(locked, q0[..., None])[..., 0])
    q = _anderson(residual, seed)
    force, opened, slip, defect = contact(q)
    # 逐阶回代到有限元方程 / Reconstruct every FE harmonic in metres.
    qh, fh = _phasors(q), _phasors(force)
    work = np.zeros(len(weights))
    damping, fe_error, jump_error = 0.0, 0.0, 0.0
    for h, m in enumerate(terms):
        reaction = lift @ fh[h].ravel()
        u = m.response[:, 0] - m.response[:, 1:] @ reaction
        r = m.z @ u + m.b.T @ reaction - m.load
        fe_error = max(fe_error, np.linalg.norm(r))
        jump_error = max(jump_error, np.max(abs(1e6 * (lift.T @ (m.b @ u)) - qh[h].ravel())))
        if h == 1:
            axial = 1e6 * abs(m.axial @ u)
            supplied = -1e6 * pi * (m.load @ u).imag
        damping += 1e6 * pi * h * m.omega * np.vdot(u, m.c @ u).real
        # ∮ T·du_t = π Σ h Im(T_h·conj(q_h)). Normal elasticity stores zero net work.
        work += pi * h * (fh[h, :, 1:] * qh[h, :, 1:].conj()).imag.sum(axis=1)

    energy_error = abs(supplied - damping - work.sum())
    if not (fe_error < 1e-6 and jump_error < 2e-9 and energy_error < 1e-6 and min(work) > -1e-9):
        raise ArithmeticError(
            f"Check FE/port/energy balance: {fe_error}, {jump_error}, {energy_error}"
        )
    row = dict(
        frequency_Hz=round(terms[1].omega / tau, 10),
        preload_N=law.preload,
        points=len(weights),
        H=len(terms) - 1,
        samples=law.samples,
        axial_um=axial,
        open_points=int(np.count_nonzero(opened > 0)),
        slip_points=int(sum(slip)),
        open_area_time=weights @ opened,
        open_max=opened.max(),
        slip_area=weights @ slip,
        work_uJ=work.sum(),
        input_uJ=supplied,
        damping_uJ=damping,
        energy_error_uJ=energy_error,
        fe_error_N=fe_error,
        jump_error_um=jump_error,
        history_error_N=max(defect * weights),
    )
    return row, opened, work


def _plot(rows, face, opened, work):
    import matplotlib.pyplot as plt

    # Show the same five 2800 Hz cases for both spatial models.
    cases = [
        r
        for r in rows
        if np.isclose(r["frequency_Hz"], 2800) and r["H"] == 5 and r["samples"] == 256
    ]
    if len(cases) != 10:
        raise ValueError("Expected two models at each of five preloads")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), width_ratios=(1.5, 1), layout="constrained")
    fig.suptitle(
        "EO4   /   2800 Hz     •     1 vs 16 shroud contacts     •     H = 5, 256 intervals",
        fontsize=14,
    )
    for ax, field, title in zip(
        axes[:, 0],
        ("axial_um", "work_uJ"),
        ("Mean axial motion, fundamental (µm)", "Friction loss per joint and cycle (µJ)"),
    ):
        y = np.arange(len(cases) // 2)
        for idx, color in enumerate(("#869ab5", "#097f77")):
            values = [r[field] for r in cases[idx::2]]
            bars = ax.barh(
                y + 0.34 * (idx - 0.5),
                values,
                height=0.32,
                label=("1 point", "16 points")[idx],
                color=color,
            )
            ax.bar_label(
                bars,
                labels=[f"{v:.3f}" if v > 1e-10 else "0" for v in values],
                padding=4,
                fontsize=9,
            )
        ax.set_yticks(y, [f"{r['preload_N']:g}" for r in cases[::2]])
        ax.invert_yaxis()
        ax.set_ylabel("Joint preload (N)")
        ax.set_title(title, loc="left")
        ax.margins(x=0.22)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.xaxis.set_visible(False)
    axes[0, 0].legend(loc="upper right", frameon=False)
    z, r = face[:, 2] * 1e3, np.linalg.norm(face[:, :2], axis=1) * 1e3
    for ax, values, title in zip(
        axes[:, 1],
        (opened * 100, work * 1000),
        ("0.105 N   /   Open time (% of period)", "4.6 N   /   Loss at each node (nJ)"),
    ):
        ax.scatter(z, r, c=values, cmap="Blues", marker="s", s=1250, vmin=0)
        for x, y, v in zip(z, r, values):
            ax.text(
                x,
                y,
                f"{v:.1f}" if v > 1e-8 else "0",
                color="white" if v > 0.65 * max(values) else "#152636",
                ha="center",
                va="center",
                fontsize=9,
            )
        ax.set(
            xlim=(-0.85, 5.85),
            ylim=(44.15, 50.85),
            xlabel="Axial position (mm)",
            ylabel="Radius (mm)",
            aspect="equal",
            xticks=[0, 1.67, 3.33, 5],
            yticks=[45, 46.67, 48.33, 50],
        )
        ax.set_title(title)
        ax.spines[:].set_visible(False)
    fig.savefig(OUT / "distributed.png", dpi=160)
    plt.close(fig)


def main():
    rows = []
    for hz, preloads in [(2800, (0.05, 0.105, 0.5, 2.0, 4.6)), (2700, (0.1,))]:
        terms, area = maps(hz, 5)
        for p in preloads:
            # 分别检查采样和截断 / Vary one discretization at a time.
            for h, samples in ((1, 256), (3, 64), (3, 128), (3, 256), (5, 256)):
                law = Law(kn=0.22, kt=0.10, preload=p, mu=0.30, samples=samples)
                for lumped in (True, False):
                    row, opened, work = solve(terms[: h + 1], area, law, lumped=lumped)
                    rows.append(row)
                    if h == 5 and not lumped and hz == 2800:
                        if p == 0.105:
                            opening = opened
                        elif p == 4.6:
                            losses = work
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "distributed.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    x, _, _, _, _, _, (_, high), _ = geometry()
    _plot(rows, x[high], opening, losses)
    print(
        f"{len(rows)} solves, max FE residual {max(r['fe_error_N'] for r in rows):.3g} N, "
        f"max energy mismatch {max(r['energy_error_uJ'] for r in rows):.3g} uJ"
    )


if __name__ == "__main__":
    main()
