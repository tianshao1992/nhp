"""可控谱与实际刚度 / Real SPD experiments, with a separately computed reference."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.fft import dstn


@dataclass
class System:
    name: str
    a: sparse.csr_matrix
    b: np.ndarray
    reference: np.ndarray
    condition: float | None = None
    observer: sparse.csr_matrix | None = None
    box: tuple[int, float] | None = None


def grid(side, dim=2, *, kind="shift", columns=1, manufactured=False):
    """五点或七点差分 / Dirichlet box with exact sine eigenvectors.

    The same random load is expressed in physical coordinates before scaling.
    In the penalty case solve the rank-one update by Sherman-Morrison.
    """
    n = side**dim
    if side < 3 or dim not in (2, 3) or columns < 1:
        raise ValueError("Expected a 2D/3D grid and at least one RHS")
    low = 4 * dim * np.sin(np.pi / (2 * (side + 1))) ** 2
    shift = {"shift": 1.0, "poisson": 0.0, "units": 1.0, "penalty": 1.0, "near": -0.999 * low}[kind]
    offsets, bands = [0], [2 * dim + shift]
    for j in range(dim):
        stride = side**j
        mask = np.full(n - stride, -1.0)
        if j < dim - 1:
            mask.reshape(-1, stride)[side - 1 :: side] = 0.0
        offsets.extend([-stride, stride])
        bands.extend([mask, mask])
    a = sparse.diags(bands, offsets, shape=(n, n), format="csr")
    del mask, bands
    b = np.asfortranarray(np.random.default_rng(42).standard_normal((columns, n)).T)
    cond = (4 * dim - low + shift) / (low + shift)
    box = (side, shift) if dim == 3 and kind in ("shift", "poisson") else None
    if manufactured:
        if box is None:
            raise ValueError("Expected a 3D shifted or unshifted box")
        # An independent reference for the DST method. Assemble b from the CSR.
        a.sort_indices()
        return System(f"box-{kind}-{side}", a, a @ b, b, cond, box=box)
    eig = 4 * np.sin(np.pi * np.arange(1, side + 1) / (2 * (side + 1))) ** 2
    lam = shift + eig[:, None] + eig[None, :]
    if dim == 3:
        lam = lam[..., None] + eig

    def invert(v):
        # Sine transform type I is its own inverse in orthonormal scaling.
        y = dstn(v.reshape(lam.shape), type=1, norm="ortho")
        y /= lam
        return dstn(y, type=1, norm="ortho", overwrite_x=True).ravel()

    x = np.empty_like(b)
    for j in range(columns):
        x[:, j] = invert(b[:, j])
    if kind == "units":
        d = np.geomspace(1.0, 1e4, n)
        s = sparse.diags(d)
        a = s @ a @ s
        b *= d[:, None]
        x /= d[:, None]
        cond = None
    if kind == "penalty":
        # k (u_i-u_j)^2 / 2. 两节点相对位移的罚刚度。
        i = n // 2 + side // 2
        v = np.zeros(n)
        v[i : i + 2] = [1.0, -1.0]
        w = invert(v)
        x -= np.outer(w, (v @ x) / (1e-8 + v @ w))
        u = sparse.csr_matrix(v)
        a = a + 1e8 * (u.T @ u)
        cond = None
    a.sort_indices()
    return System(f"{kind}-{dim}d-{side}", a, b, x, cond, box=box)


def clustered(n=10000):
    """Two eigenvalues despite a large condition number. 两点谱的反例。"""
    if n < 2 or n % 2:
        raise ValueError("Use a positive even size")
    k = 1e6
    block = np.array([[k + 1, 1 - k], [1 - k, k + 1]]) / 2
    a = sparse.kron(sparse.eye(n // 2), block, format="csr")
    b = np.random.default_rng(42).standard_normal((n, 1))
    y = b.reshape(-1, 2)
    x = y.mean(axis=1, keepdims=True) * (1 - 1 / k) + y / k
    return System("cluster", a, b, x.reshape(-1, 1), k)


def weak_mode(side=100):
    """Small residual, large response error near resonance. 只激励首末两阶。"""
    model = grid(side, kind="poisson")
    # Set (λ_min − ω²)/(λ_max − ω²) = 10⁻⁹ on the positive side of the first pole.
    low = 8 * np.sin(np.pi / (2 * (side + 1))) ** 2
    high = 8 - low
    w2 = (low - 1e-9 * high) / (1 - 1e-9)
    a = model.a - w2 * sparse.eye(side**2, format="csr")
    i = np.arange(1, side + 1)
    u = np.sqrt(2 / (side + 1)) * np.sin(i * np.pi / (side + 1))
    v = u * (-1.0) ** (i + 1)
    first, last = [np.outer(z, z).reshape(-1, 1) for z in (u, v)]
    b = last + 5e-9 * first
    x = last / (high - w2) + 5e-9 * first / (low - w2)
    return System("weak-mode", a, b, x, 1e9)


def interior(name, columns=1):
    """Craig–Bampton constraint-mode RHS. 使用独立的稀疏 LU 对照。"""
    from research.cuda_fem.reduction_benchmark import rotor, shroud

    case = {"shroud": shroud, "rotor": rotor}[name]()
    k, b = case.fe.K, case.boundary
    if not 1 <= columns <= len(b):
        raise ValueError("Invalid interface width")
    i = np.setdiff1d(np.arange(k.shape[0]), b)
    a = k[i][:, i]
    if sparse.linalg.norm(a - a.T) > 1e-12 * sparse.linalg.norm(a):
        raise ArithmeticError("Expected a symmetric assembly")
    a = ((a + a.T) * 0.5).tocsr()
    a.sort_indices()
    loads = -k[i][:, b[:columns]].toarray(order="F")
    lu = sparse.linalg.splu(a.tocsc(), permc_spec="MMD_AT_PLUS_A")
    return System(name, a, loads, lu.solve(loads))
