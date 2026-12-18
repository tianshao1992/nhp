"""8 叶自由与刚接极限，144 扇区几何审计 / No friction identification or preload solve."""

import argparse
from math import pi

import numpy as np
from scipy.spatial.transform import Rotation

from nhp.fem.cyclic import match
from nhp.models.ndcsi4 import ROT, assemble, connections, shroud_map, spectrum, trace

from .h20 import assemble_h20
from .mesh import OUT, apdl, simple, source

__all__ = ["ROT", "assemble", "connections", "shroud_map", "spectrum", "trace"]


def compare_archive(download):
    """与存档频率对照 / Compare distinct frequencies, not degenerate eigenvector bases."""
    mm, bodies, groups = apdl("H20", download)
    x = mm * 1e-3
    fe = assemble_h20(x, bodies[0])
    predicted = spectrum(x, fe, groups, tied=True, count=7, orders=4)
    rows = []
    for nd, values in enumerate(predicted):
        ref = np.unique(np.loadtxt(source(f"nd{nd}", download), skiprows=1))
        for j, (f, g) in enumerate(zip(ref, values), 1):
            rows.append((nd, j, f, g, abs(g / f - 1)))
    worst = max(row[-1] for row in rows)
    print(f"8 sectors H20, {len(rows)} reference frequencies, max relative difference {worst:.6g}")
    if len(rows) != 15 or not worst < 1e-5:
        raise ArithmeticError("Unexpected archived frequencies")
    np.savetxt(
        OUT / "frequencies.csv",
        rows,
        delimiter=",",
        fmt=["%d", "%d", "%.8f", "%.10f", "%.9g"],
        header="nd,rank,archive_Hz,computed_Hz,relative_error",
        comments="",
    )


def audit(x, bodies, groups):
    """144 叶输入。Report nearest-node distances, not physical normal gaps."""
    rotation = Rotation.from_rotvec([-2 * pi / 144, 0, 0]).as_matrix()
    print(f"144 sectors, {len(x)} nodes and {sum(map(len, bodies))} T10 cells per sector")
    for prefix in ("", "TOP_"):
        high, dist = match(x, groups[prefix + "LOW"], groups[prefix + "HIGH"], rotation)
        print(
            f"{prefix}LOW: {np.unique(high).size}/{len(high)} unique, "
            f"distance {dist.min():.6g} to {dist.max():.6g} mm"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch pinned numerical inputs")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    small = simple(args.download)
    large = apdl(144, args.download)
    x, cells, groups = small
    fe = assemble(x, cells)
    print(f"H8 sector mass {fe.M.sum() / 3:.10g} kg")
    hz = np.stack([spectrum(x, fe, groups, tied=t) for t in (False, True)])
    print("8 sectors, first four sorted frequencies [Hz], ND = 0..4")
    print("Open\n", hz[0].round(4), "\nTied\n", hz[1].round(4))
    audit(*large)
    compare_archive(args.download)
    if args.plot:
        from .plot import summary

        summary(small, large, hz)
