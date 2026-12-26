"""子域内稀疏分解，界面上迭代 / Matrix-free Schur PCG for real SPD systems."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.linalg import norm
from scipy.sparse import csr_matrix, issparse
from scipy.sparse.linalg import LinearOperator, SuperLU, cg, splu

from .pcg import _coarse


@dataclass(frozen=True)
class SchurResult:
    """x has the input shape. All diagnostics are per RHS, including vectors."""

    x: np.ndarray
    steps: np.ndarray
    residual: np.ndarray
    scaled_residual: np.ndarray
    restarts: np.ndarray
    converged: bool


@dataclass(frozen=True)
class _Domain:
    interior: np.ndarray
    trace: np.ndarray
    coupling: csr_matrix
    factor: SuperLU


def _factor(a):
    """Symmetric permutations and positive pivots for each SPD principal block."""
    try:
        lu = splu(
            a.tocsc(),
            permc_spec="MMD_AT_PLUS_A",
            diag_pivot_thresh=0,
            options={"SymmetricMode": True, "Equil": False},
        )
    except RuntimeError as error:
        raise ArithmeticError("Singular subdomain or interface block") from error
    pivots = lu.U.diagonal()
    if (
        not np.array_equal(lu.perm_r, lu.perm_c)
        or not np.isfinite(pivots).all()
        or np.any(pivots <= 0)
    ):
        raise ArithmeticError("Expected positive definite principal blocks")
    return lu


def _domains(a, labels, interface):
    """Extract only active trace columns, even for many small subdomains."""
    ids = np.flatnonzero(labels >= 0)
    ids = ids[np.argsort(labels[ids], kind="stable")]
    cuts = np.flatnonzero(np.diff(labels[ids])) + 1
    for interior in np.split(ids, cuts):
        # 局部行只允许连接同一子域或界面 / No hidden cross-domain edges.
        local = a[interior].tocoo()
        neighbors = labels[local.col]
        boundary = neighbors == -1
        if np.any((neighbors != labels[interior[0]]) & ~boundary):
            raise ValueError("An edge crosses interiors. Move separator DOFs to the interface")
        trace, col = np.unique(local.col[boundary], return_inverse=True)
        coupling = csr_matrix(
            (local.data[boundary], (local.row[boundary], col)),
            shape=(len(interior), len(trace)),
        )
        inside = ~boundary
        col = np.searchsorted(interior, local.col[inside])
        diagonal = csr_matrix(
            (local.data[inside], (local.row[inside], col)),
            shape=(len(interior), len(interior)),
        )
        yield _Domain(interior, np.searchsorted(interface, trace), coupling, _factor(diagonal))


class SchurPCG:
    """Factor the interiors once, solve each new load on the interface Γ.

    labels[i] is -1 on Γ and a nonnegative subdomain ID elsewhere. No edges
    may cross two distinct interiors. Supply a real SPD matrix after eliminating
    constraints. The local pivots and observed curvature do not certify global SPD.

    界面默认用 A_ΓΓ 的对角预条件，principal 改用该主块的稀疏分解。
    coarse 可选少量界面模态，按升序排列的界面自由度逐行给出。
    The Schur complement is never assembled. Each action uses local backsolves.
    """

    def __init__(self, a, labels, *, preconditioner="jacobi", coarse=None):
        if (
            not issparse(a)
            or a.ndim != 2
            or not a.shape[0]
            or a.shape[0] != a.shape[1]
            or np.iscomplexobj(a)
        ):
            raise ValueError("Expected a nonempty real square sparse matrix")
        labels = np.asarray(labels)
        if labels.shape != (a.shape[0],) or labels.dtype.kind != "i" or np.any(labels < -1):
            raise ValueError("Expected one signed integer label >= -1 per row")
        g = self.interface = np.flatnonzero(labels == -1)
        if not 0 < len(g) < len(labels):
            raise ValueError("Expected both interior and interface DOFs")
        if preconditioner not in ("jacobi", "principal"):
            raise ValueError("Choose jacobi or principal")

        a = csr_matrix(a, dtype=float, copy=True)
        a.sum_duplicates()
        a.eliminate_zeros()
        d = a.diagonal()
        if not np.isfinite(a.data).all() or np.any(d <= 0):
            raise ValueError("Expected finite coefficients and positive diagonal")
        self.host = a
        self.scale = 1 / np.sqrt(d)
        defect = a - a.T
        if defect.nnz:
            if norm(defect.data) > 1e-12 * norm(a.data):
                raise ValueError("Expected symmetric positive definite input")
            a = (a + a.T) * 0.5
            a.eliminate_zeros()
        del defect

        self.domains = list(_domains(a, labels, g))
        self.boundary = a[g][:, g].tocsr()
        self.factor_nnz = sum(part.factor.nnz for part in self.domains)
        if preconditioner == "principal":
            lu = _factor(self.boundary)
            self.factor_nnz += lu.nnz
            self._base = lu.solve
        else:
            inverse = 1 / d[g]
            self._base = lambda r: inverse * r
        self._t = None
        if coarse is not None:
            self._t, self._st = _coarse(self.operator, coarse)

    @property
    def operator(self):
        """S v = A_ΓΓ v − Σ Bᵢᵀ Aᵢᵢ⁻¹ (Bᵢ v), Bᵢ = AᵢΓ."""
        return LinearOperator(
            self.boundary.shape, matvec=self._action, matmat=self._action, dtype=float
        )

    def _action(self, v):
        y = self.boundary @ v
        for part in self.domains:
            b, t = part.coupling, part.trace
            if len(t):
                y[t] -= b.T @ part.factor.solve(b @ v[t])
        if v.ndim == 1 and v.any() and not 0 < v @ y < np.inf:
            raise ArithmeticError("Nonpositive or non-finite Schur curvature")
        return y

    def _precondition(self, r):
        # Q = TTᵀ, TᵀST = I. 双侧投影保持对称 / Q + (I−QS) M⁻¹ (I−SQ).
        if self._t is None:
            return self._base(r)
        c = self._t.T @ r
        z = self._base(r - self._st @ c)
        return z + self._t @ (c - self._st.T @ z)

    def _column(self, b, rtol, maxiter):
        x = np.zeros_like(b)
        if not b.any():
            return x, 0, 0.0, 0.0, 0
        g = self.interface
        nb, ns = norm(b), norm(self.scale * b)
        # 保守绝对容差 / Bound both full residuals assuming exact local recovery.
        atol = rtol * min(nb, ns / self.scale[g].max())
        if not np.sqrt(np.finfo(float).tiny) < atol < np.sqrt(np.finfo(float).max):
            raise ArithmeticError("Rescale the load before solving")

        steps = restarts = 0

        def count(_):
            nonlocal steps
            steps += 1

        op = self.operator
        pre = LinearOperator(op.shape, matvec=self._precondition, dtype=float)
        residual = b
        while True:
            # Condense the true residual, solve S du = f, then recover all interiors.
            f = residual[g]
            for part in self.domains:
                if len(part.trace):
                    f[part.trace] -= part.coupling.T @ part.factor.solve(residual[part.interior])
            start = None if self._t is None else self._t @ (self._t.T @ f)
            previous = steps
            du, info = cg(
                op, f, x0=start, M=pre, atol=atol, rtol=0, maxiter=maxiter - steps, callback=count
            )
            if info < 0:
                raise ArithmeticError(f"Schur PCG breakdown {info}")
            x[g] += du
            for part in self.domains:
                i = part.interior
                x[i] += part.factor.solve(residual[i] - part.coupling @ du[part.trace])
            residual = b - self.host @ x
            raw, scaled = norm(residual) / nb, norm(self.scale * residual) / ns
            if not np.isfinite([raw, scaled]).all():
                raise ArithmeticError("Non-finite true residual")
            # 无界面迭代时至多再作一次缺陷校正，避免舍入误差导致空转。
            if max(raw, scaled) <= rtol or steps >= maxiter or (previous == steps and restarts):
                return x, steps, raw, scaled, restarts
            restarts += 1

    def solve(self, b, *, rtol=1e-8, maxiter=1500):
        """Solve a vector or narrow block column by column. 逐列核对原始方程。"""
        b = np.asarray(b)
        if (
            b.ndim not in (1, 2)
            or len(b) != self.host.shape[0]
            or not b.size
            or b.dtype.kind not in "iuf"
            or not np.isfinite(b).all()
        ):
            raise ValueError("Expected finite real loads of shape (n,) or (n, m)")
        if (
            not 0 < rtol < 1
            or isinstance(maxiter, bool)
            or not isinstance(maxiter, Integral)
            or maxiter < 1
        ):
            raise ValueError("Expected 0 < rtol < 1 and a positive iteration budget")
        rhs = np.asarray(b, dtype=float).reshape(len(b), -1)
        x = np.empty_like(rhs)
        steps, restarts = np.zeros((2, rhs.shape[1]), dtype=int)
        raw, scaled = np.zeros((2, rhs.shape[1]))
        for j, load in enumerate(rhs.T):
            x[:, j], steps[j], raw[j], scaled[j], restarts[j] = self._column(load, rtol, maxiter)
        passed = bool(max(raw.max(), scaled.max()) <= rtol)
        return SchurResult(x.reshape(b.shape), steps, raw, scaled, restarts, passed)
