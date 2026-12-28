"""Rotor 67 整盘与接头 / Plot the TD-45 mesh and nominal blade-root offsets."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb

from .td45 import ARCHIVE_SHA, DEFAULT, SECTORS, compare_ring, project, read_member, read_mesh

INK, BLUE, TEAL, ORANGE = "#153044", "#53718b", "#006d79", "#c24b20"


def annulus(ax, full):
    """提取外表面，仅用于显示 / Orthographic view of exterior SOLID186 faces."""
    labels, xyz, solids, _ = read_mesh(full, SECTORS)
    # Outward corner ordering. Adjacent solids contribute opposite faces with the same IDs.
    corners = np.array(
        [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    )
    faces = solids[:, corners].reshape(-1, 4)
    _, index, counts = np.unique(np.sort(faces), axis=0, return_index=True, return_counts=True)
    exposed = index[counts == 1]
    points = xyz[np.searchsorted(labels, faces[exposed])]
    # View from just off the rotor axis. Depth-sort front faces and shade by their normals.
    angle = np.radians(29)
    c, s = np.cos(angle), np.sin(angle)
    view = points @ np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    u, v = view[:, 2] - view[:, 0], view[:, 3] - view[:, 1]
    normal = np.cross(u, v)
    front = np.flatnonzero(normal[:, 2] > 0)
    order = front[np.argsort(view[front, :, 2].mean(axis=1))]
    unit = normal[order] / np.linalg.norm(normal[order], axis=1, keepdims=True)
    light = 0.44 + 0.56 * np.clip(unit @ [-0.35, 0.42, 0.83], 0, 1)
    # Each sector has 1140 blade and 700 disk elements in alternating blocks.
    element = exposed[order] // len(corners)
    colors = np.array([to_rgb("#bbdbea"), to_rgb("#8faabb"), to_rgb("#ff9956")])
    region = (element % 1840 >= 1140).astype(int)
    region[element < 1140] = 2
    rgb = colors[region] * light[:, None]
    xy = view[order, :, :2] * 1000
    ax.add_collection(PolyCollection(xy, facecolors=rgb, edgecolors=rgb * 0.83, linewidth=0.25))
    ax.autoscale_view()
    ax.margins(0.025)
    ax.set_aspect("equal")
    ax.axis("off")
    return len(labels), len(solids)


def detail(mesh, graph, xyz, blade, disk):
    """展开至轴向与切向的正投影 / Use one fixed tangential direction for this view."""
    x = xyz[np.unique(blade)]
    _, gap, _, _ = project(x, xyz[disk])
    angle = np.arctan2(*x.mean(axis=0)[1::-1])
    tangent = np.array([-np.sin(angle), np.cos(angle), 0])
    coords = np.column_stack([xyz[:, 2], (xyz - x.mean(axis=0)) @ tangent]) * 1e3
    boundary = [0, 4, 1, 5, 2, 6, 3, 7]
    for f, fill, stroke in [(disk, "#ecf2f6", "#8baabb"), (blade, "#ffe5cf", ORANGE)]:
        mesh.add_collection(
            PolyCollection(
                coords[f[:, boundary]], facecolors=fill, edgecolors=stroke, linewidth=0.85
            )
        )
    mesh.autoscale_view()
    mesh.margins(0.02)
    mesh.set_aspect("equal")
    mesh.axis("off")

    graph.axhline(0, color=BLUE, lw=1)
    graph.scatter(
        x[:, 2] * 1000,
        gap * 1e6,
        c=np.where(gap < 0, TEAL, ORANGE),
        s=28,
        edgecolor="white",
        linewidth=0.45,
    )
    graph.set(
        xlim=(-4, 94),
        ylim=(-90, 485),
        xticks=np.arange(0, 91, 15),
        yticks=[0, 100, 200, 300, 400],
        xlabel="Axial coordinate  (mm)",
        ylabel="Signed offset  (µm)",
    )
    graph.grid(axis="y", color="#dde7ec", lw=0.8)
    graph.spines[:].set_visible(False)
    graph.tick_params(colors=BLUE, length=0, pad=5)
    graph.set_axisbelow(True)
    return gap * 1e6


def plot(path=DEFAULT):
    with Path(path).open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("Expected the ANSYS 2025 R1 TD-45 archive")
        with ZipFile(source) as archive:
            sector = read_member(archive, "sector_FE_model.dat").decode("latin1")
            full = read_member(archive, "full_360_FE_model.dat").decode("latin1")
    geometry = compare_ring(sector, full)
    fig = plt.figure(figsize=(14, 7.8), facecolor="white")

    def text(x, y, label, size=12, color=INK, bold=False):
        fig.text(
            x,
            y,
            label,
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
            va="center",
        )

    nodes, elements = annulus(fig.add_axes([0.006, 0.07, 0.505, 0.80]), full)
    gap = detail(
        fig.add_axes([0.55, 0.545, 0.42, 0.295]),
        fig.add_axes([0.603, 0.156, 0.365, 0.245]),
        *geometry,
    )
    text(0.029, 0.945, "Rotor 67   /   22-blade assembly", 19, INK, True)
    text(0.029, 0.889, f"{nodes:,} nodes   ·   {elements:,} solid elements", 12, BLUE)
    text(0.55, 0.945, "Blade root   /   axial–tangential view", 16, INK, True)
    text(0.55, 0.89, "Blade   38 faces", 12, ORANGE, True)
    text(0.728, 0.89, "Disk   105 faces", 12, BLUE, True)
    text(0.55, 0.478, "Normal projection of 189 blade nodes", 15, INK, True)
    text(0.55, 0.43, f"{sum(gap < 0)} negative   ·   min {gap.min():.1f} µm", 11, TEAL, True)
    text(0.763, 0.43, f"{sum(gap > 0)} positive   ·   max {gap.max():.1f} µm", 11, ORANGE, True)
    text(0.029, 0.038, "ANSYS TD-45   /   2025 R1   ·   Bonded reference model", 10, BLUE)
    text(0.55, 0.038, "Nominal geometry only. Operating clearances are unknown.", 10, BLUE)
    target = DEFAULT.parent / "overview.png"
    target.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(target, dpi=165)
    plt.close(fig)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT)
    plot(parser.parse_args().file)
