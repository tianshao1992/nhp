"""由真实节点作图 / H8 mesh, sorted eigenvalues and a separate 144-sector geometry."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from scipy.spatial.transform import Rotation

from .mesh import OUT

INK, BLUE, TEAL, RED = "#17324c", "#426889", "#007e80", "#ca5328"


def summary(small, large, hz):
    fig, (ring, modes, sector) = plt.subplots(
        1, 3, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=(1.1, 1.1, 1))
    )
    fig.subplots_adjust(left=0.02, right=0.98, top=0.79, bottom=0.17, wspace=0.25)
    fig.text(0.028, 0.914, "Adjacent blade shrouds", size=18, weight="bold", color=INK)
    fig.text(
        0.028,
        0.852,
        "NDCSI4-2018   /   Linear limits on the eight-blade model and a separate geometry audit",
        size=10,
        color=BLUE,
    )
    x, cells, groups = small
    # 投影最外侧四边形面 / Select the flat z = max face, regardless of local numbering.
    faces = np.array(
        [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    )
    f = cells[:, faces].reshape(-1, 4)
    front = f[np.isclose(x[f, 2], x[:, 2].max()).all(axis=1)]
    for j in range(8):
        y = x @ Rotation.from_euler("z", -45 * j, degrees=True).as_matrix().T
        ring.add_collection(
            PolyCollection(
                y[front, :2],
                edgecolors=BLUE,
                lw=0.32,
                facecolors="#9fd5ce" if j == 0 else "#d7e4ed",
            )
        )
        edge = y[groups["TOP_HIGH"], :2]
        ring.plot(*edge.T, color=RED, lw=2.5)
    ring.autoscale_view()
    ring.set_aspect("equal")
    ring.axis("off")
    ring.set_title("8 blades   /   16 pairs per joint", color=INK, size=11)
    ring.text(0, 0, "H8", ha="center", va="center", color=INK, weight="bold", size=12)
    for series, c, label in zip(hz, [TEAL, RED], ["Open", "Tied"]):
        modes.plot(np.arange(5), series[:, 0] / 1000, "o-", lw=2, color=c, label=label)
    modes.set(xticks=range(5), xlabel="Nodal diameter", ylim=(2, 8.4))
    modes.set_title("Lowest frequency   /   kHz", color=INK, size=11)
    modes.spines[:].set_visible(False)
    modes.grid(axis="y", color="#dbe4ea")
    modes.tick_params(colors=BLUE, length=0, pad=6)
    modes.legend(frameon=False, loc="upper left")
    # 仅显示外缘 / View down the shaft. Highlight the two named surface sets.
    x, bodies, groups = large
    for j in range(-2, 3):
        y = x @ Rotation.from_euler("x", 2.5 * j, degrees=True).as_matrix().T
        ids = np.unique(bodies[1])
        sector.scatter(*y[ids, 1:].T, s=0.45, color=TEAL if j == 0 else BLUE, alpha=0.42, lw=0)
        for name in ("TOP_LOW", "TOP_HIGH"):
            sector.scatter(*y[groups[name], 1:].T, s=1.2, color=RED, lw=0)
    sector.set_aspect("equal")
    sector.axis("off")
    sector.set_title("5 of 144 sectors   /   geometry only", color=INK, size=11)
    fig.text(
        0.03,
        0.035,
        "Orange marks the shroud faces. The two meshes have different geometry and boundary conditions.",
        color=BLUE,
        size=9,
    )
    fig.savefig(OUT / "shrouds.png", dpi=165)
    plt.close(fig)
