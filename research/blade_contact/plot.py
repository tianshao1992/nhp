"""Plot the actual z = 10 face and the two Fourier truncations."""

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from .turbotopo import DATA, RESULTS


def surface(name):
    """只画最外层面片。Order each face in the original Y-X plane."""
    with h5py.File(DATA / name) as file:
        mesh = file["Data_EF/maillage"]
        ids, xyz = mesh["NOE_NUM"][:], mesh["NOE_COORD"][:]
        faces = []
        for cell in mesh["MAI_NOE"][:]:
            points = xyz[np.searchsorted(ids, cell[cell > 0])]
            face = points[points[:, 2] == 10, 1::-1]
            if len(face) >= 3:
                y, x = (face - face.mean(axis=0)).T
                faces.append(face[np.argsort(np.arctan2(x, y))])
        return faces


def compare(xyz, omega, ref, dc, ac, tied):
    blue, red, grey = "#006e76", "#c34c27", "#607892"
    fig = plt.figure(figsize=(12, 5.6), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(1, 1.25, 3.4), height_ratios=(2.1, 1))
    full, root = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[:, 1])
    frf = fig.add_subplot(grid[0, 2])
    error = fig.add_subplot(grid[1, 2], sharex=frf)
    for name, fill, line in [("aube_ABQ.h5", "#bde4e0", blue), ("disque_ABQ.h5", "#dfe6ee", grey)]:
        faces = surface(name)
        for ax in (full, root):
            ax.add_collection(PolyCollection(faces, facecolors=fill, edgecolors=line, lw=0.45))
    front = xyz[xyz[:, 2] == 10]
    for ax, width, height, title in [
        (full, 16, (28, 154), "Blade and disk"),
        (root, 10, (86, 104), "Root detail"),
    ]:
        ax.scatter(front[:, 1], front[:, 0], color=red, s=18 if ax is root else 8)
        ax.set(xlim=(-width, width), ylim=height, aspect="equal")
        ax.set_title(title, loc="left", fontsize=12, color=blue, fontweight="bold")
        ax.axis("off")
    full.scatter(-1, 149.996674, color=red, marker="*", s=80)
    root.annotate(
        "937 / 271",
        (6.086, 94.414),
        (1, 87.6),
        color=red,
        arrowprops=dict(arrowstyle="->", color=red),
    )
    root.text(0.5, -0.07, "6 of 36 pairs on z = 10", ha="center", transform=root.transAxes)
    frf.set_title(
        "TurboTopo   /   Forced response at node 1055, Y",
        loc="left",
        color=blue,
        fontsize=12,
        fontweight="bold",
    )
    frf.plot(omega, tied, "--", color=grey, label="Tied limit")
    frf.plot(omega, ac, color=red, lw=1.8, label="H1 only")
    frf.plot(omega, dc, color=blue, lw=2, label="DC + H1")
    frf.scatter(omega, ref, s=19, facecolor="white", edgecolor=blue, label="pyHarm CSV", zorder=4)
    frf.legend(frameon=False, loc="upper left")
    frf.set(ylabel="Coefficient norm", ylim=(0, 2.45))
    error.plot(omega, 100 * (ac / ref - 1), ".-", color=red)
    error.plot(omega, 100 * (dc / ref - 1), ".-", color=blue)
    error.set(xlabel="Excitation frequency (rad/s)", ylabel="vs. CSV (%)")
    for ax in (frf, error):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e2e8eb")
        ax.set_xlim(5429.5, 5466.5)
    fig.savefig(RESULTS / "comparison.png", dpi=165, bbox_inches="tight")
    plt.close(fig)
