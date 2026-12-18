"""八叶高阶模型 / Reassemble the independent SOLID186 benchmark using scikit-fem."""

import numpy as np
from scipy import sparse

from nhp.fem import FEMatrices


def assemble_h20(x, cells):
    """x in m. Use a 2³ rule for stiffness and a 3³ rule for consistent mass."""
    from skfem import ElementHexS2
    from skfem.quadrature import get_quadrature

    element = ElementHexS2()
    # ANSYS corner and edge nodes in the order of ElementHexS2.doflocs.
    cells = cells[:, [6, 2, 5, 7, 1, 3, 4, 0, 18, 13, 14, 9, 10, 17, 12, 19, 15, 8, 11, 16]]
    vertices = x[cells]

    def rule(order):
        points, weights = get_quadrature(element, order)
        # 保留积分点轴 / Edge derivatives require array-valued coordinates in scikit-fem 12.
        shapes, grads = map(np.asarray, zip(*(element.lbasis(points, j) for j in range(20))))
        for shape, grad, weight in zip(shapes.T, grads.transpose(2, 0, 1), weights):
            np.testing.assert_allclose(element.doflocs.T @ grad, np.eye(3), atol=1e-13)
            jac = vertices.transpose(0, 2, 1) @ grad
            det = np.linalg.det(jac)
            if np.any(det <= 0):
                raise ValueError("Non-positive H20 Jacobian")
            yield shape, grad @ np.linalg.inv(jac), det * weight

    # 三维各向同性弱式 / Integrate the 3×3 sub-block of each node pair.
    mu = 200e9 / 2.6
    lam = 1.5 * mu
    k = np.zeros((len(cells), 20, 3, 20, 3))
    mass = np.zeros((len(cells), 20, 20))
    for _, g, w in rule(3):
        k += w[:, None, None, None, None] * (
            lam * np.einsum("nai,nbj->naibj", g, g)
            + mu * np.einsum("naj,nbi->naibj", g, g)
            + mu * np.einsum("nab,ij->naibj", g @ g.transpose(0, 2, 1), np.eye(3))
        )
    for shape, _, w in rule(5):
        mass += 7850 * w[:, None, None] * np.outer(shape, shape)

    def scatter(local, ids, size):
        rows, cols = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
        return sparse.csr_matrix((local.ravel(), (rows.ravel(), cols.ravel())), shape=(size, size))

    dofs = (cells[:, :, None] * 3 + np.arange(3)).reshape(-1, 60)
    m = sparse.kron(scatter(mass, cells, len(x)), np.eye(3), format="csr")
    m.eliminate_zeros()
    return FEMatrices(M=m, K=scatter(k, dofs, 3 * len(x)))
