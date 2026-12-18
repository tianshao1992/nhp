"""整盘线性装配 / T4 elasticity, nonmatching traces and cyclic assembly."""

from itertools import combinations

import numpy as np
from scipy import sparse

from nhp.fem import FEMatrices


def tetrahedra(x, cells, young, poisson, density):
    """线性四面体，一致质量 / Isotropic tetrahedra with consistent mass, xyz per node."""
    vertices = x[cells]
    volume = np.linalg.det(vertices[:, 1:] - vertices[:, :1]) / 6
    if np.any(volume <= 0):
        raise ValueError("Expected positively oriented, nondegenerate tetrahedra")
    # Shape functions N_i = [1,x,y,z] P^{-1}[:,i]. Voigt shear uses engineering strain.
    p = np.ones((len(cells), 4, 4))
    p[:, :, 1:] = vertices
    dx, dy, dz = np.moveaxis(np.linalg.inv(p)[:, 1:], 1, 0)
    b = np.zeros((len(cells), 6, 12))
    b[:, 0, 0::3], b[:, 1, 1::3], b[:, 2, 2::3] = dx, dy, dz
    b[:, 3, 0::3], b[:, 3, 1::3] = dy, dx
    b[:, 4, 0::3], b[:, 4, 2::3] = dz, dx
    b[:, 5, 1::3], b[:, 5, 2::3] = dz, dy
    mu = young / (2 * (1 + poisson))
    d = mu * np.diag([2, 2, 2, 1, 1, 1])
    d[:3, :3] += 2 * mu * poisson / (1 - 2 * poisson)
    mass = density / 20 * np.kron(1 + np.eye(4), np.eye(3))
    dofs = (3 * cells[:, :, None] + np.arange(3)).reshape(-1, 12)

    def assemble(local):
        entries = (volume[:, None, None] * local).ravel()
        rows, cols = np.repeat(dofs, 12, axis=1), np.tile(dofs, (1, 12))
        a = sparse.csr_matrix((entries, (rows.ravel(), cols.ravel())), (3 * len(x),) * 2)
        a.eliminate_zeros()
        return a

    return FEMatrices(M=assemble(mass), K=assemble(b.transpose(0, 2, 1) @ d @ b))


def face_weights(rz, triangles, targets):
    """以原三角面插值 / Barycentric trace, preserving affine fields in (r,z)."""
    p = np.column_stack((rz, np.ones(len(rz))))
    w = np.einsum("id,tdj->itj", p[targets], np.linalg.inv(p[triangles]))
    face = w.min(axis=2).argmax(axis=1)
    weights = w[np.arange(len(targets)), face]
    # Allow tiny extrapolation at rounded edges, never silently bridge a large gap.
    if weights.min() < -1e-3:
        raise ValueError("A slave node lies outside the master trace")
    rows = np.repeat(np.arange(len(targets)), 3)
    cols = triangles[face].ravel()
    return sparse.csr_matrix((weights.ravel(), (rows, cols)), (len(targets), len(rz)))


def interface(x, cells, fixed, master, slave, angle, *, report=False):
    """返回 u_s = T0 q_s + T1 q_{s+1}。The next sector rotates by signed angle."""
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    # Include the clamped end of the radial cut in interpolation, before deleting fixed DOFs.
    radial = x[master, :2].mean(axis=0)
    radial /= np.linalg.norm(radial)
    on_plane = np.abs(x[fixed, :2] @ [-radial[1], radial[0]]) < 5e-6
    nodes = np.r_[master, fixed[on_plane]]
    faces = np.vstack([cells[:, f] for f in combinations(range(4), 3)])
    faces = faces[np.isin(faces, nodes).all(axis=1)]
    triangles, counts = np.unique(np.sort(faces), axis=0, return_counts=True)
    triangles = triangles[counts == 1]
    np.testing.assert_array_equal(np.unique(triangles), np.sort(nodes))
    rz = np.column_stack((np.linalg.norm(x[:, :2], axis=1), x[:, 2]))
    weights = face_weights(rz, triangles, slave)
    mismatch = np.linalg.norm((weights @ x) @ rot.T - x[slave], axis=1).max()
    if mismatch > 5e-6:
        raise ValueError(f"Trace geometry mismatch {mismatch:.3g} m")
    if report:
        print(
            f"Trace: {len(triangles)} triangles, min weight {weights.min():.3g}, "
            f"max xyz mismatch {1e6 * mismatch:.3f} um"
        )
    free = np.setdiff1d(np.arange(len(x)), np.r_[fixed, slave])
    eye = sparse.eye(len(x), format="csr")
    t0 = sparse.kron(eye[:, free], np.eye(3), format="csr")
    t1 = sparse.kron(eye[:, slave] @ weights[:, free], rot, format="csr")
    return free, t0, t1


def blocks(a, t0, t1):
    """单扇区贡献 / Diagonal and forward blocks of the periodic ring."""
    return t0.T @ a @ t0 + t1.T @ a @ t1, t0.T @ a @ t1


def ring(diag, forward, sectors):
    """整盘坐标以各扇区局部轴表示 / Sparse annulus in sector-local axes."""
    shift = sparse.eye(sectors, format="csr")[np.roll(np.arange(sectors), -1)]
    off = sparse.kron(shift, forward, format="csr")
    return sparse.kron(sparse.eye(sectors), diag, format="csr") + off + off.T


def cyclic(diag, forward, phase):
    """节径分块 / Hermitian matrix for q_{s+1} = exp(-i phase) q_s."""
    off = np.exp(-1j * phase) * forward
    return diag + off + off.conj().T
