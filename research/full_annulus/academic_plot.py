"""Academic Rotor 振型与节径图 / Rebuild the stationary tuned annulus from cyclic modes."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from scipy.sparse.linalg import eigsh

from .academic import DEFAULT, PITCH, SECTORS, read_sector
from .assembly import blocks, cyclic, interface, tetrahedra

INK, MUTED, TEAL, ORANGE = "#153044", "#53718b", "#006d79", "#c24b20"
SIGNED = LinearSegmentedColormap.from_list(
    "bending", ["#064783", "#4faaca", "#dfe8ed", "#f4a14e", "#b93a20"]
)
SHOW = (0, 2, 5, 9)


def spectrum(mesh):
    """四阶频率，恢复含约束节点的第一阶振型。Phase origin at probe 884."""
    fe = tetrahedra(mesh.x, mesh.cells, young=210e9, poisson=0.3, density=7800.0)
    free, t0, t1 = interface(mesh.x, mesh.cells, mesh.fixed, mesh.left, mesh.right, PITCH)
    m, k = blocks(fe.M, t0, t1), blocks(fe.K, t0, t1)
    hz, shapes = [], {}
    az = np.arctan2(mesh.x[:, 1], mesh.x[:, 0])
    tangent = np.column_stack((-np.sin(az), np.cos(az), np.zeros(len(az))))
    for h in range(SECTORS // 2 + 1):
        phase = h * PITCH
        mh, kh = cyclic(*m, phase), cyclic(*k, phase)
        lam, modes = eigsh(kh, M=mh, k=4, sigma=0, v0=np.ones(3 * len(free)))
        kv = kh @ modes
        rel = np.linalg.norm(kv - (mh @ modes) * lam, axis=0) / np.linalg.norm(kv, axis=0)
        if np.any(lam <= 0) or not rel.max() < 1e-6:
            raise ValueError(f"Failed eigenpair check for order {h}")
        hz.append(np.sqrt(np.sort(lam)) / (2 * np.pi))
        if h in SHOW:
            u = ((t0 + np.exp(-1j * phase) * t1) @ modes[:, np.argmin(lam)]).reshape(-1, 3)
            u *= np.exp(-1j * np.angle(u[mesh.probe] @ tangent[mesh.probe]))
            wave = np.exp(-1j * phase * np.arange(SECTORS))
            value = (wave[:, None, None] * u).real
            signed = np.einsum("sij,ij->si", value, tangent)
            shapes[h] = value, signed / np.max(np.abs(signed))
    return np.array(hz), shapes


def surface(mesh):
    """只保留外露三角面。Remove both radial cuts, keeping their adjacent hub surfaces."""
    faces = mesh.cells[:, [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]].reshape(-1, 3)
    _, indices, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    faces = faces[indices[counts == 1]]
    az = np.arctan2(mesh.x[:, 1], mesh.x[:, 0])
    for edge in (mesh.left, mesh.right):
        on_plane = np.abs(az - az[edge].mean()) < 2e-5
        faces = faces[~on_plane[faces].all(axis=1)]
    return faces


def draw_mode(ax, mesh, faces, shape=None, *, large=False):
    """正投影，使用实际三角面着色。Plot signed local circumferential displacement."""
    if shape is None:
        points = np.repeat(mesh.x[None], SECTORS, axis=0)
        signed = np.zeros(points.shape[:2])
    else:
        u, signed = shape
        # Scale display displacement to 6% of the undeformed rotor radius.
        r = np.linalg.norm(mesh.x[:, :2], axis=1).max()
        points = mesh.x + u * (0.06 * r / np.linalg.norm(u, axis=-1).max())
    tilt = np.deg2rad(28 if large else 19)
    a, b = np.cos(tilt), np.sin(tilt)
    view = np.array([[1, 0, 0], [0, a, b], [0, -b, a]])
    for j in range(SECTORS):
        c, s = np.cos(j * PITCH), np.sin(j * PITCH)
        points[j] = points[j] @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) @ view
    tri = points[:, faces].reshape(-1, 3, 3)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    visible = np.flatnonzero(normal[:, 2] > 0)
    order = visible[np.argsort(tri[visible, :, 2].mean(axis=1))]
    unit = normal[order] / np.linalg.norm(normal[order], axis=1, keepdims=True)
    light = 0.59 + 0.41 * np.clip(unit @ [-0.35, 0.38, 0.85], 0, 1)
    shade = signed[:, faces].mean(axis=2).ravel()[order]
    colors = SIGNED((shade + 1) / 2)[:, :3] * light[:, None]
    ax.add_collection(
        PolyCollection(
            tri[order, :, :2],
            facecolors=colors,
            edgecolors=colors * (0.86 if large or shape is None else 1.0),
            linewidths=0.28,
        )
    )
    ax.autoscale_view()
    ax.margins(0.008)
    ax.set_aspect("equal")
    ax.axis("off")


def plot(path=DEFAULT):
    mesh = read_sector(path)
    hz, shapes = spectrum(mesh)
    faces = surface(mesh)
    print(f"Exterior triangles {len(faces) * SECTORS}, frequencies [Hz]")
    print(hz.round(4))
    fig = plt.figure(figsize=(15, 8.6), facecolor="white")

    def text(x, y, label, size=12, color=INK, bold=False, align="left"):
        fig.text(
            x,
            y,
            label,
            fontsize=size,
            color=color,
            va="center",
            ha=align,
            weight="bold" if bold else "normal",
        )

    text(0.029, 0.941, "Academic Rotor   /   18 sectors", 21, INK, True)
    text(0.029, 0.886, "60,912 degrees of freedom   ·   Stationary, tuned disk", 12, MUTED)
    text(
        0.029,
        0.828,
        f"Two nodal diameters   ·   First mode   ·   {hz[2, 0]:.3f} Hz",
        14,
        TEAL,
        True,
    )
    draw_mode(fig.add_axes([0.009, 0.145, 0.492, 0.66]), mesh, faces, shapes[2], large=True)

    bar = fig.add_axes([0.077, 0.106, 0.35, 0.016])
    bar.imshow(np.linspace(0, 1, 256)[None], cmap=SIGNED, aspect="auto", extent=(-1, 1, 0, 1))
    bar.set(yticks=[], xticks=[-1, 0, 1], xticklabels=["−1", "0", "+1"])
    bar.spines[:].set_visible(False)
    bar.tick_params(length=0, colors=MUTED, labelsize=10, pad=3)
    text(0.252, 0.039, "Normalized circumferential displacement", 11, MUTED, align="center")

    text(0.54, 0.941, "Natural frequency by nodal diameter", 18, INK, True)
    text(0.54, 0.886, "Four lowest eigenfrequencies at each order", 12, MUTED)
    ax = fig.add_axes([0.588, 0.485, 0.353, 0.35])
    h = np.arange(len(hz))
    for i, color in enumerate([TEAL, ORANGE, "#5e66aa", "#406884"]):
        ax.plot(h, hz[:, i], color=color, marker="o", lw=2, ms=5, markeredgecolor="white", mew=0.7)
        ax.text(9.24, hz[-1, i], f"#{i + 1}", va="center", color=color, weight="bold", fontsize=11)
    ax.scatter(2, hz[2, 0], s=115, facecolor="none", edgecolor=TEAL, lw=1.5, zorder=4)
    ax.set(xlim=(-0.15, 10), ylim=(0, 1350), xticks=h, yticks=np.arange(0, 1251, 250))
    ax.set_xlabel("Nodal diameter", color=INK, fontsize=11, labelpad=7)
    ax.set_ylabel("Frequency (Hz)", color=INK, fontsize=11, labelpad=7)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0, pad=5, labelsize=10)
    ax.grid(axis="y", color="#dbe4ec", lw=0.8)
    ax.set_axisbelow(True)

    text(0.54, 0.366, "Original mesh and first-mode shapes", 15, INK, True)
    for center, h in zip([0.584, 0.698, 0.812, 0.926], [None, 0, 5, 9]):
        draw_mode(fig.add_axes([center - 0.052, 0.132, 0.104, 0.19]), mesh, faces, shapes.get(h))
        caption = "Undeformed" if h is None else f"ND {h}  ·  {hz[h, 0]:.2f} Hz"
        text(center, 0.11, caption, 10.5, INK, True, "center")
    text(0.54, 0.039, "Peak deflection scaled to 6% of the rotor radius for display.", 10, MUTED)
    target = DEFAULT.parent / "modes.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=160)
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=str, default=DEFAULT)
    plot(parser.parse_args().file)
