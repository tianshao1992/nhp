"""TD-45 homogeneous SOLID186 / 8- or 14-point H20 and 3×3 W15 rules in SI units."""

from itertools import product

import numpy as np
from scipy import sparse

# MAPDL H20 nodes in ElementHexS2 order. A wedge collapses the third and fourth corners.
HEX = [6, 2, 5, 7, 1, 3, 4, 0, 18, 13, 14, 9, 10, 17, 12, 19, 15, 8, 11, 16]
WEDGE = [0, 1, 2, 4, 5, 6, 8, 9, 11, 12, 13, 15, 16, 17, 18]


def brick_rule(reduced=False):
    """Default degree-five cube moments or 2³ Gauss points for ETCONTROL stiffness."""
    from skfem import ElementHexS2
    from skfem.quadrature import get_quadrature

    element = ElementHexS2()
    if reduced:
        points, weights = get_quadrature(element, 3)
    else:
        corners = np.array(list(product((-1, 1), repeat=3))) * np.sqrt(19 / 33)
        faces = np.vstack([np.eye(3), -np.eye(3)]) * np.sqrt(19 / 30)
        points = (np.vstack([corners, faces]).T + 1) / 2
        weights = np.repeat([121.0, 320.0], [8, 6]) / (8 * 361)
    values, deriv = map(np.asarray, zip(*(element.lbasis(points, i) for i in range(20))))
    return values.T, deriv.transpose(2, 0, 1), weights


def prism(p):
    """W15 on r,s ≥ 0, r+s ≤ 1, 0 ≤ z ≤ 1. Six corners and nine midsides."""
    r, s, z = p
    bary = np.array([1 - r - s, r, s])
    edge = 4 * bary * np.roll(bary, -1)
    return np.r_[
        (1 - z) * bary * (2 * bary - 1 - 2 * z),
        z * bary * (2 * bary + 2 * z - 3),
        (1 - z) * edge,
        z * edge,
        4 * z * (1 - z) * bary,
    ]


def wedge_rule():
    """Three equal triangle weights × three line points. Complex-step polynomial derivatives."""
    z, w = np.polynomial.legendre.leggauss(3)
    triangle = [(2 / 3, 1 / 6), (1 / 6, 2 / 3), (1 / 6, 1 / 6)]
    q = np.array([(r, s, t) for t in (z + 1) / 2 for r, s in triangle])
    values = np.array([prism(p) for p in q])
    derivatives = np.array([[prism(p + 1e-24j * e).imag / 1e-24 for e in np.eye(3)] for p in q])
    return values, derivatives.transpose(0, 2, 1), np.repeat(w / 12, 3)


def _groups(x, cells, reduced=False):
    if cells.ndim != 2 or cells.shape[1] != 20 or not len(cells) or cells.dtype.kind not in "iu":
        raise ValueError("Expected TD-45 H20 connectivity")
    if cells.min() < 0 or cells.max() >= len(x):
        raise ValueError("Expected zero-based connectivity")
    is_prism = cells[:, 2] == cells[:, 3]
    for wedge, mask in ((False, ~is_prism), (True, is_prism)):
        if not mask.any():
            continue
        rows = cells[mask]
        nodes = rows[:, WEDGE if wedge else HEX]
        if np.any(np.diff(np.sort(nodes, axis=1), axis=1) == 0):
            raise ValueError("Unsupported SOLID186 degeneration")
        if wedge and not np.array_equal(rows[:, [3, 7, 10, 14, 19]], rows[:, [2, 6, 2, 6, 18]]):
            raise ValueError("Unexpected W15 connectivity")
        values, deriv, weights = wedge_rule() if wedge else brick_rule(reduced)
        corners = x[nodes]
        jac = (corners - corners[:, :1]).transpose(0, 2, 1)[:, None] @ deriv
        det = np.linalg.det(jac)
        if not np.all(det > 0):
            raise ValueError("Nonpositive reference Jacobian")
        yield nodes, values, deriv, jac, det * weights


def groups(x, cells, *, reduced=False):
    """Full integration control unless requested otherwise."""
    for nodes, _, deriv, jac, dv in _groups(x, cells, reduced):
        yield nodes, deriv @ np.linalg.inv(jac), dv


def auto_groups(x, cells):
    """ETCONTROL,SET equivalent for TD-45 stiffness only. Keep 14-point brick mass."""
    return groups(x, cells, reduced=True)


def mass(x, cells, density):
    """Reference consistent mass. Element-level mass can be semidefinite."""
    if not 0 < density < np.inf:
        raise ValueError("Expected finite positive density")
    m = sparse.csr_matrix((len(x), len(x)))
    for nodes, values, _, _, dv in _groups(x, cells):
        local = values.T @ (values * (density * dv[..., None]))
        rows, cols = np.broadcast_arrays(nodes[:, :, None], nodes[:, None, :])
        m += sparse.csr_matrix((local.ravel(), (rows.ravel(), cols.ravel())), shape=m.shape)
    return sparse.kron(m, np.eye(3), format="csr")
