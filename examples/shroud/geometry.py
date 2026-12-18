"""八叶盘的几何与线性极限 / NDCSI4-2018 H8 mesh, stationary with a clamped bore."""

import argparse
from csv import writer
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from research.shroud.mesh import simple
from research.shroud.run import PITCH, ROT, assemble, connections, shroud_map, spectrum, trace

OUT = Path(__file__).resolve().parents[1] / "2010_reduced_frf/results/shroud"
FACES = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]


def _patch(x, cells, side):
    """每个平面四边形的面积均分给四角 / Lump the nine original face areas onto 16 nodes."""
    faces = cells[:, FACES].reshape(-1, 4)
    faces = faces[np.isin(faces, side).all(axis=1)]
    if len(faces) != 9 or len(side) != 16:
        raise ValueError("Expected a 3 by 3 H8 shroud face")
    a, b, c, d = x[faces].transpose(1, 0, 2)
    areas = 0.5 * np.linalg.norm(np.cross(c - a, d - b), axis=1)
    nodal = np.bincount(faces.ravel(), weights=np.repeat(areas / 4, 4), minlength=len(x))
    if not (np.all(areas > 0) and np.all(nodal[side] > 0)):
        raise ValueError("Degenerate or incomplete shroud surface")
    return faces, nodal[side]


def sector(download=False):
    """只约束内径与盘切面 / Return the unconstrained FE matrices and the open-shroud trace.

    crown = (LOW, HIGH). weights[i] is the area fraction of pair i on one joint.
    """
    x, cells, groups = simple(download)
    disk, crown = connections(x, groups)
    t0, t1 = trace(len(x), groups["DIRICHLET"], [disk])
    _, low = _patch(x, cells, crown[0])
    _, high = _patch(x, cells, crown[1])
    np.testing.assert_allclose(low, high, rtol=1e-6, atol=0)
    return x, cells, groups, assemble(x, cells), t0, t1, crown, high / high.sum()


def _contact(x, t0, t1, crown, weights):
    """独立计算相邻面位移与三向虚功 / Check compression, radial and axial work separately."""
    low, high = crown
    mismatch = np.linalg.norm(x[high] - x[low] @ ROT.T, axis=1).max()
    if not mismatch < 5e-9:
        raise ArithmeticError("Shroud faces do not match after the pitch rotation")
    # 当前面法向为顺时针切向 / HIGH is at azimuth 90° minus half the pitch.
    radial = np.array([np.sin(PITCH / 2), np.cos(PITCH / 2), 0.0])
    axial = np.array([0.0, 0.0, 1.0])
    frame = np.array([np.cross(radial, axial), radial, axial])
    np.testing.assert_allclose(x[high] @ frame[0], 0, atol=5e-9)
    loads = np.kron(weights[:, None], np.eye(3))
    rng = np.random.default_rng(18)
    work_error = 0.0
    for nd in range(8):
        phase = nd * PITCH
        wave = np.exp(-1j * phase)
        t = t0 + wave * t1
        w = shroud_map(len(x), crown, phase) @ t
        q = rng.normal(size=t.shape[1]) + 1j * rng.normal(size=t.shape[1])
        u = (t @ q).reshape(-1, 3)
        jump = (u[high] - wave * u[low] @ ROT.T) @ frame.T
        np.testing.assert_allclose(w @ q, jump.ravel(), rtol=0, atol=1e-12)
        work = q.conj() @ (w.conj().T @ loads)
        error = np.max(abs(work - jump.conj().T @ weights))
        if not error < 1e-12:
            raise ArithmeticError("Inconsistent virtual work")
        work_error = max(work_error, error)
    return mismatch, work_error


def _ring(fe, t0, t1, hz):
    """直接拼整环，振型沿周向作 FFT / Compare 15 full-ring modes without splitting doublets."""
    eye = sparse.eye(8, format="csr")
    shift = eye[np.roll(np.arange(8), -1)]
    t = sparse.kron(eye, t0, format="csr") + sparse.kron(shift, t1, format="csr")
    m, k = (t.T @ sparse.kron(eye, a, format="csr") @ t for a in (fe.M, fe.K))
    v0 = np.random.default_rng(9).normal(size=k.shape[0])
    lam, u = eigsh(k, M=m, k=15, sigma=0, v0=v0)
    ku = k @ u
    residual = np.linalg.norm(ku - (m @ u) * lam, axis=0) / np.linalg.norm(ku, axis=0)
    if not (np.all(lam > 0) and residual.max() < 1e-7):
        raise ArithmeticError("Unreliable full-ring eigenpairs")
    frequency = np.sqrt(lam) / (2 * np.pi)
    wave = np.fft.rfft(u.reshape(8, -1, len(lam)), axis=0)
    nd = np.linalg.norm(wave, axis=1).argmax(axis=0)

    # ND 1–3 的共轭行波成对 / Standing-wave pairs share a frequency, not a unique basis.
    branches = np.repeat(np.arange(5), [1, 2, 2, 2, 1])
    row, rank = np.unravel_index(
        np.argsort(hz[branches], axis=None)[: len(lam)], hz[branches].shape
    )
    expected = hz[branches[row], rank]
    np.testing.assert_array_equal(nd, branches[row])
    np.testing.assert_allclose(frequency, expected, rtol=1e-7, atol=0)
    return np.column_stack(
        (nd, rank + 1, expected, frequency, abs(frequency / expected - 1), residual)
    )


def _plot(x, cells, high, weights, hz, ring):
    """原网格的轴向投影和接触面 / Top view, local contact quadrature and modal limits."""
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure

    ink, muted, teal, orange = "#16334C", "#516D82", "#00796E", "#CE4C21"
    fig = Figure(figsize=(15, 5.9), facecolor="white")
    fig.text(
        0.025, 0.917, "Eight-blade disc   /   Shroud contact", color=ink, size=20, weight="bold"
    )
    fig.text(
        0.025,
        0.861,
        "NDCSI4-2018    •    303 H8 elements per sector    •    Clamped bore, stationary disc",
        color=muted,
        size=11,
    )
    for left, title in [
        (0.025, "A    Adjacent sectors"),
        (0.35, "B    One contact face"),
        (0.66, "C    Lowest frequency by nodal diameter"),
    ]:
        fig.text(left, 0.766, title, color=ink, weight="bold", size=12)

    # 顶面与高侧接触边 / Actual H8 top faces and the HIGH edge shared by sectors 0 and 1.
    disc = fig.add_axes([0.018, 0.090, 0.286, 0.655])
    faces = cells[:, FACES].reshape(-1, 4)
    top = faces[np.isclose(x[faces, 2], x[:, 2].max()).all(axis=1)]
    nodes = x * 1e3
    for j in range(8):
        color = {0: "#74CFC1", 1: "#83B8DE"}.get(j, "#DFE9F1")
        disc.add_collection(
            PolyCollection(nodes[top, :2], facecolor=color, edgecolor=muted, lw=0.36)
        )
        nodes = nodes @ ROT.T
    edge = 1e3 * x[high[np.isclose(x[high, 2], x[:, 2].max())], :2]
    edge = edge[np.argsort(edge[:, 0])]
    disc.plot(*edge.T, color=orange, lw=3.2, solid_capstyle="round")
    disc.annotate(
        "Joint",
        xy=edge.mean(axis=0),
        xytext=(36, 48),
        color=orange,
        weight="bold",
        arrowprops=dict(arrowstyle="->", color=orange, lw=1.4),
    )
    disc.text(0, 0, "45° pitch", ha="center", va="center", color=ink, size=11, weight="bold")
    disc.set(xlim=(-52, 54), ylim=(-52, 53), aspect="equal")
    disc.axis("off")

    # 点面积正比于载荷份额 / Marker area follows the nodal share of a uniform pressure.
    face = fig.add_axes([0.362, 0.237, 0.224, 0.467])
    quads, nodal = _patch(x, cells, high)
    rz = np.column_stack((np.linalg.norm(x[:, :2], axis=1), x[:, 2])) * 1e3
    face.add_collection(PolyCollection(rz[quads], facecolor="#FFF4EC", edgecolor="#CC9B80", lw=1.2))
    face.scatter(*rz[high].T, s=weights * 4200, c=orange, zorder=3)
    for (r, z), w in zip(rz[high], weights):
        face.text(
            r,
            z,
            str(round(w * 36)),
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
            weight="bold",
            zorder=4,
        )
    face.set(
        aspect="equal",
        xlim=(44.58, 50.42),
        ylim=(-0.42, 5.42),
        xticks=[45, 50],
        yticks=[0, 5],
        xlabel="Radius (mm)",
        ylabel="Axial position (mm)",
    )
    fig.text(
        0.345,
        0.071,
        f"{nodal.sum() * 1e6:.1f} mm²    /    Nodal area share ≈ label ÷ 36",
        color=muted,
        size=10,
    )

    modal = fig.add_axes([0.682, 0.205, 0.288, 0.485])
    for label, color, sector_hz, direct in zip(("Open", "Tied"), (teal, orange), hz, ring):
        modal.plot(range(5), sector_hz[:, 0] / 1000, color=color, lw=2.5, label=f"{label} sector")
        first = [direct[direct[:, 0] == nd, 3].min() for nd in range(5)]
        modal.plot(
            range(5),
            np.array(first) / 1000,
            "o",
            ms=4.3,
            mfc="white",
            mew=1.2,
            mec=ink,
            label="Full ring" if label == "Tied" else None,
        )
        modal.text(
            3.81,
            first[4] / 1000 + 0.13,
            f"{first[4] / 1000:.3f}",
            ha="right",
            color=color,
            weight="bold",
            va="bottom",
        )
    modal.set(
        xlim=(-0.15, 4.22),
        ylim=(2.1, 8.15),
        xticks=range(5),
        yticks=range(3, 9),
        xlabel="Nodal diameter",
        ylabel="Frequency (kHz)",
    )
    modal.grid(axis="y", color="#DBE5ED", lw=0.8)
    modal.legend(frameon=False, loc="upper left", labelcolor=ink)
    for ax in (face, modal):
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=muted, length=0, pad=4)
        ax.xaxis.label.set_color(ink)
        ax.yaxis.label.set_color(ink)
    error = np.max(ring[:, :, 4])
    fig.text(
        0.66,
        0.071,
        f"15 modes per limit    /    Max. relative difference {error:.1e}",
        color=muted,
        size=10,
    )
    fig.savefig(OUT / "geometry.png", dpi=170)


def check(download=False):
    """两种线性极限分别对照 / Compare open and perfectly tied shrouds with the full ring."""
    x, cells, groups, fe, t0, t1, crown, weights = sector(download)
    mismatch, work = _contact(x, t0, t1, crown, weights)
    print(f"Shroud rotation mismatch {mismatch * 1e9:.4g} nm, max virtual work error {work:.3g}")
    tied = trace(len(x), groups["DIRICHLET"], connections(x, groups))
    hz = np.stack([spectrum(x, fe, groups, tied=bind) for bind in (False, True)])
    ring = np.stack([_ring(fe, t0, t1, hz[0]), _ring(fe, *tied, hz[1])])
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "geometry.csv").open("w", newline="", encoding="utf8") as stream:
        table = writer(stream)
        table.writerow(
            [
                "shroud",
                "ring_rank",
                "nd",
                "nd_rank",
                "sector_Hz",
                "ring_Hz",
                "relative_error",
                "ring_residual",
            ]
        )
        for label, rows in zip(("open", "tied"), ring):
            print(
                f"{label}: max frequency error {rows[:, 4].max():.3g}, "
                f"max residual {rows[:, 5].max():.3g}"
            )
            for rank, (nd, order, *values) in enumerate(rows, 1):
                table.writerow([label, rank, int(nd), int(order), *values])
    _plot(x, cells, crown[1], weights, hz, ring)
    return hz, ring


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download", action="store_true", help="Fetch the pinned H8 mesh if absent"
    )
    check(parser.parse_args().download)
