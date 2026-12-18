"""8 叶自由与刚接极限，144 扇区几何审计 / No friction identification or preload solve."""

import argparse
from math import pi

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from scipy.spatial.transform import Rotation

from nhp.fem import FEMatrices
from research.full_annulus.assembly import blocks, cyclic

from .h20 import assemble_h20
from .mesh import OUT, apdl, match, simple, source

PITCH = pi / 4
ROT = Rotation.from_rotvec([0, 0, -PITCH]).as_matrix()


def assemble(x, cells):
    """Abaqus C3D8 → scikit-fem H8. 2×2×2 Gauss, SI units, consistent mass."""
    from skfem import Basis, BilinearForm, ElementHex1, ElementVector, MeshHex, asm
    from skfem.helpers import dot
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    nodes = cells[:, [6, 2, 5, 7, 1, 3, 4, 0]]
    mesh = MeshHex(x.T.copy(), nodes.T.copy(), sort_t=False)
    basis = Basis(mesh, ElementVector(ElementHex1()), intorder=3)
    if np.min(basis.mapping.detDF(basis.X)) <= 0:
        raise ValueError("Non-positive H8 Jacobian")
    np.testing.assert_array_equal(basis.nodal_dofs.T.ravel(), np.arange(3 * len(x)))
    k = asm(linear_elasticity(*lame_parameters(210e9, 0.3)), basis)
    m = asm(BilinearForm(lambda u, v, w: 7860.0 * dot(u, v)), basis)
    return FEMatrices(M=m, K=k)


def connections(x, groups):
    """LOW → HIGH. Rebuild pairs instead of relying on the published contact table."""
    pairs = []
    for name in ("", "TOP_"):
        low = groups[name + "LOW"]
        high, error = match(x, low, groups[name + "HIGH"], ROT)
        if np.unique(high).size != len(low) or error.max() > 5e-9:
            raise ValueError("Expected matching faces within 5 nm")
        pairs.append((low, high))
    return pairs


def trace(n, fixed, pairs):
    """盘切面连续，刚接极限另加叶冠约束 / u_j = T0 q_j + T1 q_(j+1)."""
    low, high = map(np.concatenate, zip(*pairs))
    keep = ~np.isin(low, fixed)
    np.testing.assert_array_equal(keep, ~np.isin(high, fixed))
    free = np.setdiff1d(np.arange(n), np.r_[fixed, high])
    eye = sparse.eye(n, format="csr")
    t0 = sparse.kron(eye[:, free], np.eye(3), format="csr")
    links = eye[:, high[keep]] @ eye[low[keep]][:, free]
    return t0, sparse.kron(links, ROT, format="csr")


def shroud_map(n, pair, phase):
    """单接头相对位移 / Rows per node: compression, radial, axial. Use B* for forces."""
    low, high = pair
    eye = sparse.eye(n, format="csr")
    c, s = np.cos(PITCH / 2), np.sin(PITCH / 2)
    frame = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (
        sparse.kron(eye[high], frame) - np.exp(-1j * phase) * sparse.kron(eye[low], frame @ ROT)
    ).tocsr()


def spectrum(x, fe, groups, *, tied, count=4, orders=5):
    """每个节径独立求解。Tied shrouds are an ideal upper stiffness limit."""
    pairs = connections(x, groups)
    frequencies = np.empty((orders, count))
    t0, t1 = trace(len(x), groups["DIRICHLET"], pairs if tied else pairs[:1])
    m, k = (blocks(a, t0, t1) for a in (fe.M, fe.K))
    for nd in range(orders):
        phase = nd * PITCH
        a, b = cyclic(*k, phase), cyclic(*m, phase)
        lam, v = eigsh(a, M=b, k=count, sigma=0, v0=np.random.default_rng(10).random(a.shape[0]))
        kv = a @ v
        error = np.linalg.norm(kv - (b @ v) * lam, axis=0) / np.linalg.norm(kv, axis=0)
        if not (np.all(lam > 0) and max(error) < 1e-7):
            raise ArithmeticError("Unreliable eigenpairs")
        frequencies[nd] = np.sqrt(np.sort(lam)) / (2 * pi)
        if tied:
            jump = shroud_map(len(x), pairs[1], phase) @ (t0 + np.exp(-1j * phase) * t1)
            if sparse.linalg.norm(jump) > 1e-12:
                raise ArithmeticError("Tied shroud mismatch")
    return frequencies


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
