"""Candidate solid-solid MPC with interior target nodes, checked against rigid motion."""

import numpy as np
from scipy import sparse

from nhp.fem.cyclic import match, trace
from research.full_annulus import td45
from research.mistuning.td45_quadrature import HEX


def solid_interpolation(points, x, cells, disk):
    """Project normally to locate a target face, then invert its supporting H20 map."""
    from skfem import ElementHexS2

    normal, gap, hit, _, shape = td45.project(points, x[disk], weights=True)
    owners = []
    for face in disk:
        found = np.flatnonzero(np.isin(cells, face).sum(axis=1) == 8)
        if len(found) != 1:
            raise ValueError("Expected a unique volume element adjacent to each target Q8")
        owners.append(found[0])
    support = cells[np.asarray(owners)[hit]][:, HEX]
    if not np.all(np.diff(np.sort(support, axis=1), axis=1) > 0):
        raise ValueError("The target owner must be an H20 brick")
    corners = x[support]
    edge = np.argmax(disk[hit, :, None] == support[:, None, :], axis=-1)
    np.testing.assert_array_equal(np.take_along_axis(support, edge, axis=1), disk[hit])
    element = ElementHexS2()
    projected = (shape[:, None, :] @ element.doflocs[edge])[:, 0, :]
    param = projected.copy()
    surface = (shape[:, None, :] @ x[disk[hit]])[:, 0, :]
    np.testing.assert_allclose(points, surface + normal * gap[:, None], atol=1e-13, rtol=0)
    for i in range(8):
        values, derivatives = map(np.asarray, zip(*(element.lbasis(param.T, j) for j in range(20))))
        mapped = (values.T[:, None, :] @ corners)[:, 0, :]
        if i == 0:
            np.testing.assert_allclose(mapped, surface, atol=1e-13, rtol=0)
        residual = points - mapped
        jac = corners.transpose(0, 2, 1) @ derivatives.transpose(2, 0, 1)
        if not np.all(np.linalg.det(jac) > 0):
            raise ValueError("Nonpositive target element Jacobian")
        if np.max(abs(residual)) < 1e-14:
            break
        param += np.linalg.solve(jac, residual[..., None])[..., 0]
    else:
        raise ArithmeticError("Nonconverged H20 coordinate inversion")
    extrapolation = np.maximum(0, abs(param - 0.5) - 0.5).max(axis=1)
    if extrapolation.max() > 0.25:
        raise ValueError("Excessive extrapolation for the candidate MPC")
    np.testing.assert_allclose(values.sum(axis=0), 1.0, atol=1e-13, rtol=0)
    np.testing.assert_allclose(mapped, points, rtol=0, atol=1e-13)
    return support, values.T


def solid_tie(x, cells, blade, disk, fixed, low, high):
    """Linear candidate, blade slave. No additional constraints at the periodic cut."""
    rotation = td45.rotate(np.eye(3), td45.PITCH).T
    paired, distance = match(x, low, high, rotation)
    if distance.max() > 1e-9 or len(np.unique(paired)) != len(high):
        raise ValueError("Invalid periodic pairing")
    slave = np.unique(blade)
    support, weights = solid_interpolation(x[slave], x, cells, disk)
    rows = np.repeat(slave, support.shape[1])
    mapping = sparse.csr_matrix((weights.ravel(), (rows, support.ravel())), shape=(len(x), len(x)))
    tie = sparse.kron(mapping, np.eye(3), format="csr")
    t0, t1 = trace(len(x), np.union1d(fixed, slave), [(low, paired)], rotation)
    return t0 + tie @ t0, t1 + tie @ t1
