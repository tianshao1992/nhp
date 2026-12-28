"""SOLID187 扇区 / Quadratic T10 solids and oriented T6 faces, SI units."""

import warnings

import numpy as np
from scipy import sparse
from scipy.special import roots_jacobi

from nhp.fem import FEMatrices

# ANSYS ordering: I,J,K,L, IJ,JK,KI,IL,JL,KL. A T6 uses the first three edges.
EDGES = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])


def _shape(lam):
    """Barycentric coordinates -> shape values and reference gradients."""
    d = lam.shape[1] - 1
    dl = np.vstack([-np.ones(d), np.eye(d)])
    i, j = EDGES[: 3 if d == 2 else 6].T
    n = np.column_stack([lam * (2 * lam - 1), 4 * lam[:, i] * lam[:, j]])
    corners = (4 * lam[..., None] - 1) * dl
    mids = 4 * (lam[:, i, None] * dl[j] + lam[:, j, None] * dl[i])
    return n, np.concatenate((corners, mids), axis=1)


def shape_t6(uv):
    """T6 projection weights N, ∂N/∂u, ∂N/∂v. Input rows [u,v] on the unit triangle."""
    uv = np.asarray(uv, float)
    if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
        raise ValueError("expected finite (n, 2) parameters")
    n, grad = _shape(np.column_stack([1 - uv.sum(1), uv]))
    return n, grad[:, :, 0], grad[:, :, 1]


def _duffy(dimension, order):
    """Product Gauss-Jacobi rule, exact for simplex polynomials through 2*order-1."""
    b = np.ones((1, 1))
    weight = np.ones(1)
    for power in reversed(range(dimension)):
        x, w = roots_jacobi(order, power, 0)
        x = (x + 1) / 2
        # Split the remaining barycentric coordinate into two parts.
        rem = b[:, :1] * (1 - x)
        nxt = b[:, :1] * x
        b = np.column_stack((rem.ravel(), np.repeat(b[:, 1:], order, axis=0), nxt.ravel()))
        weight = np.outer(weight, w / 2 ** (power + 1)).ravel()
    return b, weight


def _mesh(x, cells, width):
    x, cells = np.asarray(x), np.asarray(cells)
    if x.ndim != 2 or x.shape[1] != 3 or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("expected finite xyz in metres")
    if cells.ndim != 2 or cells.shape[1] != width or not len(cells) or cells.dtype.kind not in "iu":
        raise ValueError(f"expected nonempty integer connectivity with width {width}")
    if cells.min() < 0 or cells.max() >= len(x) or np.any(np.diff(np.sort(cells, axis=1)) == 0):
        raise ValueError("expected distinct zero-based nodes in every cell")
    return x.astype(float, copy=False), cells.astype(np.int32, copy=False)


def straight_t10(x, cells):
    """显式几何对照 / Return new coordinates with *all* midsides at edge midpoints."""
    x, cells = _mesh(x, cells, 10)
    if np.intersect1d(cells[:, :4], cells[:, 4:]).size:
        raise ValueError("a corner cannot also be a midside node")
    out = x.copy()
    mid = x[cells[:, EDGES]].mean(2)
    out[cells[:, 4:]] = mid
    if not np.array_equal(out[cells[:, 4:]], mid):
        raise ValueError("one midside node belongs to different edges")
    return out


def _solid_rule():
    vertex = (5 + 3 * np.sqrt(5)) / 20
    other = (1 - vertex) / 3
    return _shape(np.eye(4) * (vertex - other) + other)


def _jacobian(vertices, grad):
    return (vertices - vertices[:, :1]).transpose(0, 2, 1)[:, None] @ grad


def _scatter(values, ids, n):
    a, b = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
    return sparse.csr_matrix((values.ravel(), (a.ravel(), b.ravel())), shape=(n, n))


def assemble_t10(x, cells, *, young, poisson, density, strict=True, mass_order=2):
    """四点刚度 / Consistent mass with four points (degree 2) or exact degree 7.

    mass_order="affine" uses the corner geometry for mass only, retaining T10 interpolation.
    strict=False permits a nonpositive corner Jacobian with a warning only.
    A nonpositive stiffness quadrature Jacobian is always fatal. Four-point
    mass is semidefinite on each element. Check the constrained model separately.
    """
    x, cells = _mesh(x, cells, 10)
    if not (0 < young < np.inf and 0 < density < np.inf and -1 < poisson < 0.5):
        raise ValueError("expected positive finite E and density and -1 < nu < 0.5")
    if mass_order not in (2, 7, "affine"):
        raise ValueError("mass_order must be 2, 7 or 'affine'")
    mu = young / (2 * (1 + poisson))
    lam = 2 * mu * poisson / (1 - 2 * poisson)
    n, grad = _solid_rule()
    corners = np.linalg.det(_jacobian(x[cells], _shape(np.eye(4))[1]))
    bad = np.any(corners <= 0, axis=1)
    if bad.any():
        message = f"{bad.sum()} T10 elements have nonpositive corner Jacobians (min {corners.min():.6g} m^3)"
        if strict:
            raise ValueError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    if mass_order != 2:
        q, w = _duffy(3, 4)
        nm, gm = _shape(q)
        products = (nm[:, :, None] * nm[:, None, :]).reshape(len(q), -1)
        reference_mass = (w @ products).reshape(10, 10)
        bad_quadrature = 0
    stiffness = np.empty((len(cells), 30, 30))
    mass = np.empty((len(cells), 10, 10))
    for start in range(0, len(cells), 1024):
        sl = slice(start, start + 1024)
        vertices = x[cells[sl]]
        jac = _jacobian(vertices, grad)
        dv = np.linalg.det(jac) / 24
        if not np.all(dv > 0):
            raise ValueError("nonpositive T10 stiffness quadrature Jacobian")
        g = grad @ np.linalg.inv(jac)
        # A_ai,bj=∫N_a,i N_b,j. Integrate first, then apply the Lamé coefficients.
        h = g.reshape(len(vertices), 4, 30)
        a = (h.transpose(0, 2, 1) @ (h * dv[:, :, None])).reshape(-1, 10, 3, 10, 3)
        block = lam * a + mu * a.transpose(0, 1, 4, 3, 2)
        trace = np.trace(a, axis1=2, axis2=4)
        for i in range(3):
            block[:, :, i, :, i] += mu * trace
        stiffness[sl] = block.reshape(-1, 30, 30)
        if mass_order == 2:
            mass[sl] = density * (n.T @ (dv[:, :, None] * n))
        elif mass_order == "affine":
            det = np.linalg.det(vertices[:, 1:4] - vertices[:, :1])
            if not np.all(det > 0):
                raise ValueError("nonpositive affine tetrahedron volume")
            mass[sl] = density * det[:, None, None] * reference_mass
        else:
            det = np.linalg.det(_jacobian(vertices, gm))
            bad_quadrature += np.count_nonzero(np.any(det <= 0, axis=1))
            mass[sl] = density * ((det * w) @ products).reshape(-1, 10, 10)
    if mass_order == 7:
        if bad_quadrature:
            message = f"{bad_quadrature} T10 elements have nonpositive mass quadrature Jacobians"
            if strict:
                raise ValueError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        bad_mass = np.count_nonzero(np.linalg.eigvalsh(mass)[:, 0] <= 0)
        if bad_mass:
            raise ValueError(f"{bad_mass} T10 elements have nonpositive exact local mass")
    ids = (3 * cells[:, :, None] + np.arange(3, dtype=np.int32)).reshape(-1, 30)
    k = _scatter(stiffness, ids, 3 * len(x))
    m = sparse.kron(_scatter(mass, cells, len(x)), np.eye(3), format="csr")
    return FEMatrices(M=m, K=k)


def _face_data(x, faces, order):
    if order is None:
        # Symmetric degree-four Dunavant weights, sum = area of the unit triangle.
        q = []
        for a in (0.445948490915965, 0.091576213509771):
            q.extend(np.eye(3) * (1 - 3 * a) + a)
        q = np.array(q)
        w = np.repeat([0.111690794839005, 0.054975871827661], 3)
    else:
        q, w = _duffy(2, order)
    n, g = _shape(q)
    jac = _jacobian(x[faces], g)
    area = np.cross(jac[:, :, :, 0], jac[:, :, :, 1]) * w[None, :, None]
    if not np.all(np.linalg.norm(area, axis=2) > 0):
        raise ValueError("degenerate T6 face")
    return n, q, area


def area_t6(x, faces, *, order=None):
    """Physical surface area [m²] per curved triangle. Six points or Duffy order²."""
    x, faces = _mesh(x, faces, 6)
    _, _, area = _face_data(x, faces, order)
    return np.linalg.norm(area, axis=2).sum(1)


def pressure_t6(x, faces, pressure=1.0, *, order=None):
    """Positive p acts inward. Return the (n,3) consistent nodal force in N.

    pressure [Pa] is scalar, per-face (m,), linear (m,3) or quadratic (m,6).
    Complex amplitudes are allowed. Faces must be oriented outward.
    """
    x, faces = _mesh(x, faces, 6)
    n, q, area = _face_data(x, faces, order)
    p = np.asarray(pressure)
    if p.dtype.kind not in "iufc" or not np.isfinite(p).all():
        raise ValueError("expected finite pressure")
    if p.ndim == 0 or p.shape == (len(faces),):
        p = p.reshape(-1, 1)
    elif p.shape == (len(faces), 3):
        p = p @ q.T
    elif p.shape == (len(faces), 6):
        p = p @ n.T
    else:
        raise ValueError("expected scalar, per-face or T6 nodal pressures")
    force = np.zeros(x.shape, dtype=np.result_type(p, float))
    np.add.at(force, faces, n.T @ (-p[:, :, None] * area))
    return force
