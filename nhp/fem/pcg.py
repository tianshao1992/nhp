"""实正定稀疏求解 / Reusable PCG with optional balanced coarse correction."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.linalg import norm, solve_triangular
from scipy.sparse import csr_matrix, issparse

from .residual import _checked_residual


@dataclass(frozen=True)
class PCGResult:
    x: np.ndarray
    steps: int
    residual: float
    scaled_residual: float
    restarts: int
    converged: bool


def _coarse(a, modes):
    """Normalize a few known soft directions so that Tᵀ A T = I."""
    if np.iscomplexobj(modes):
        raise ValueError("Expected real coarse vectors")
    z = np.asarray(modes, dtype=float)
    if z.ndim == 1:
        z = z[:, None]
    n = a.shape[0]
    if z.ndim != 2 or z.shape[0] != n or not 0 < z.shape[1] <= n or not np.isfinite(z).all():
        raise ValueError("Expected a finite n by p coarse basis")
    gram = z.T @ (a @ z)
    if not np.isfinite(gram).all() or np.any(gram.diagonal() <= 0):
        raise ValueError("Expected positive energy for each coarse vector")
    scale = np.sqrt(gram.diagonal())
    gram = gram / scale[:, None] / scale
    gram = 0.5 * (gram + gram.T)
    eigenvalues = np.linalg.eigvalsh(gram)
    if eigenvalues[0] <= 1e-12 * eigenvalues[-1]:
        raise ValueError("Dependent or ill-conditioned coarse vectors")
    lower = scale[:, None] * np.linalg.cholesky(gram)
    t = solve_triangular(lower, z.T, lower=True).T
    return t, a @ t


def rigid_body_modes(nodes):
    """Three translations and three rotations in node-major (x,y,z) order.

    先生成再按实际自由度切行。仅用于三维实体位移，不能代替消除刚体零模态。
    """
    xyz = np.asarray(nodes)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or len(xyz) == 0
        or xyz.dtype.kind not in "iuf"
        or not np.isfinite(xyz).all()
    ):
        raise ValueError("Expected finite real node coordinates (n, 3)")
    xyz = xyz.astype(float)
    xyz -= xyz.mean(axis=0)
    # Uniform length scaling balances translation and rotation columns.
    radius = np.linalg.norm(xyz, axis=1).max()
    if not radius:
        raise ValueError("Coincident nodes have no rotational lever arm")
    basis = np.empty((len(xyz), 3, 6))
    basis[:, :, :3] = np.eye(3)
    for i, axis in enumerate(np.eye(3)):
        basis[:, :, i + 3] = np.cross(axis, xyz / radius)
    return basis.reshape(-1, 6)


def _nodal3(a, diagonal, xp):
    """Block Jacobi for consecutive xyz triples. 不将整张稀疏矩阵转成块格式。"""
    if len(diagonal) % 3:
        raise ValueError("nodal3 requires complete xyz triples")
    blocks = np.empty((len(diagonal) // 3, 3, 3))
    blocks[:, range(3), range(3)] = diagonal.reshape(-1, 3)
    adjacent = a.diagonal(1)
    blocks[:, 0, 1] = blocks[:, 1, 0] = adjacent[::3]
    blocks[:, 1, 2] = blocks[:, 2, 1] = adjacent[1::3]
    blocks[:, 0, 2] = blocks[:, 2, 0] = a.diagonal(2)[::3]
    # Factor in batches. Keep exactly one 3×3 inverse per node on the device.
    for start in range(0, len(blocks), 1 << 16):
        local = blocks[start : start + (1 << 16)]
        linv = np.linalg.inv(np.linalg.cholesky(local))
        local[:] = linv.transpose(0, 2, 1) @ linv
    inverse = xp.asarray(blocks)

    def apply(r):
        return (inverse @ r.reshape(len(inverse), 3, -1)).reshape(r.shape)

    return apply


class PCG:
    """Build once per real SPD matrix. Each solve accepts a real host vector.

    `coarse` gives independent physical directions for exact coarse solves.
    AMG uses candidates for interpolation. Elastic AMG requires three or six
    columns on complete xyz triples. Keep these dense bases narrow.
    `elastic-additive` adds a diagonal and a half-weighted coarse correction
    on the finest level, keeping the same aggregation as `elastic`.
    `nodal3` groups consecutive triples and requires node-major xyz numbering.
    A custom preconditioner must be a fixed linear SPD map on the chosen device.
    It must preserve the residual and return a new vector (or block for block PCG).
    必须先消除刚体零模态。正对角与对称性只是必要条件。
    """

    def __init__(self, a, *, preconditioner="jacobi", coarse=None, candidates=None, cuda=False):
        if (
            not issparse(a)
            or a.ndim != 2
            or np.iscomplexobj(a)
            or not a.shape[0]
            or a.shape[0] != a.shape[1]
        ):
            raise ValueError("Expected a nonempty real square sparse matrix")
        a = csr_matrix(a, dtype=float, copy=True)
        a.sum_duplicates()
        a.sort_indices()
        diagonal = a.diagonal()
        if not np.isfinite(a.data).all() or np.any(diagonal <= 0):
            raise ValueError("Expected finite coefficients and positive diagonal")
        defect = a - a.T
        if defect.nnz:
            if norm(defect.data) > 1e-12 * norm(a.data):
                raise ValueError("Expected symmetric positive definite input")
            # Keep the original for independent residual checks.
            symmetric = (a + a.T) * 0.5
        else:
            symmetric = a
        del defect
        self.host = a
        a = symmetric
        self.scale = 1 / np.sqrt(diagonal)
        if cuda:
            import cupy as xp
            from cupyx.scipy.sparse import csr_matrix as gpu_csr

            self.a = gpu_csr(a)
        else:
            xp, self.a = np, a
        self.xp = xp
        self.weight = xp.asarray(self.scale)
        if callable(preconditioner) and candidates is None:
            self.apply = preconditioner
        elif preconditioner in ("amg", "elastic", "elastic-additive"):
            from .multigrid import multigrid

            self.apply = multigrid(
                a,
                candidates=candidates,
                cuda=cuda,
                nodal=preconditioner != "amg",
                additive=preconditioner == "elastic-additive",
                _fine=self.a,
            )
        elif preconditioner == "jacobi" and candidates is None:
            inverse = xp.asarray(1 / diagonal)
            self.apply = lambda r: (inverse if r.ndim == 1 else inverse[:, None]) * r
        elif preconditioner == "nodal3" and candidates is None:
            self.apply = _nodal3(a, diagonal, xp)
        else:
            raise ValueError(
                "Choose jacobi, nodal3, amg, elastic, elastic-additive or a fixed SPD map. "
                "Only AMG accepts candidates"
            )
        self.t = None
        if coarse is not None:
            self.t, self.at = map(xp.asarray, _coarse(a, coarse))
        if cuda:
            xp.cuda.get_current_stream().synchronize()

    def _precondition(self, r):
        # Q = TTᵀ. 平衡预条件保持对称 / Q + (I-QA) M⁻¹ (I-AQ).
        if self.t is None:
            return self.apply(r)
        c = self.t.T @ r
        z = self.apply(r - self.at @ c)
        return z + self.t @ (c - self.at.T @ z)

    def _vector(self, v):
        if np.shape(v) != (self.host.shape[0],) or np.iscomplexobj(v):
            raise ValueError("Expected one real vector per solve")
        v = np.asarray(v, dtype=float)
        if not np.isfinite(v).all():
            raise ValueError("Expected finite vector")
        return v

    def solve(self, b, *, x0=None, rtol=1e-8, scaled_rtol=None, maxiter=1500, callback=None):
        """Stop only after checking both residuals against the original host matrix.

        递推残差若过早达标，以真实残差重新启动。Check result.converged on return.
        Optional callback(step, relative_recursive_residual) observes every update.
        """
        scaled_rtol = rtol if scaled_rtol is None else scaled_rtol
        if not (0 < rtol < 1 and 0 < scaled_rtol < 1):
            raise ValueError("Both tolerances must be between zero and one")
        if isinstance(maxiter, bool) or not isinstance(maxiter, Integral) or maxiter < 1:
            raise ValueError("Expected a positive iteration limit")
        b = self._vector(b)
        x = np.zeros_like(b) if x0 is None else self._vector(x0).copy()
        if not b.any():
            return PCGResult(np.zeros_like(b), 0, 0.0, 0.0, 0, True)

        xp = self.xp
        nb, ns = norm(b), norm(self.scale * b)
        # Dot products square these scales. Avoid underflow/overflow in PCG.
        bounds = np.finfo(float)
        if not (np.sqrt(bounds.tiny) < min(nb, ns) <= max(nb, ns) < np.sqrt(bounds.max)):
            raise ArithmeticError("Rescale the load before solving")
        if self.t is not None:
            # Include the weak response even when its load falls below rtol.
            delta = self.t @ (self.t.T @ xp.asarray(b - self.host @ x))
            x += delta if xp is np else delta.get()
        steps = restarts = 0
        while True:
            residual = _checked_residual(self.host, x, b, self.scale, rtol * nb, scaled_rtol * ns)
            raw, scaled = norm(residual) / nb, norm(self.scale * residual) / ns
            if not np.isfinite([raw, scaled]).all():
                raise ArithmeticError("Non-finite true residual")
            passed = raw <= rtol and scaled <= scaled_rtol
            if passed or steps == maxiter:
                return PCGResult(x, steps, float(raw), float(scaled), restarts, bool(passed))
            restarts += int(steps > 0)
            # Accumulate a correction from zero. Adding tiny Krylov increments
            # directly to a large old iterate can round each increment away.
            r = xp.asarray(residual)
            from_zero = steps == 0 and x0 is None and self.t is None
            u = xp.asarray(x) if from_zero else xp.zeros_like(r)
            target, scaled_target = rtol * nb, scaled_rtol * ns
            if restarts:
                target = min(target, 0.1 * norm(residual))
                scaled_target = min(scaled_target, 0.1 * norm(self.scale * residual))
            p = self._precondition(r)
            rho = r @ p
            while steps < maxiter:
                q = self.a @ p
                curvature = p @ q
                if not (0 < float(curvature) < np.inf and 0 < float(rho) < np.inf):
                    raise ArithmeticError("PCG breakdown: check matrix and preconditioner")
                alpha = rho / curvature
                u += alpha * p
                r -= alpha * q
                steps += 1
                size = float(xp.linalg.norm(r))
                if callback is not None:
                    callback(steps, size / nb)
                if size <= target and float(xp.linalg.norm(self.weight * r)) <= scaled_target:
                    break
                if steps == maxiter:
                    break
                z = self._precondition(r)
                new = r @ z
                p = z + (new / rho) * p
                rho = new
            update = u if xp is np else u.get()
            if from_zero:
                x = update
                continue
            updated = x + update
            if restarts and np.array_equal(x, updated):
                return PCGResult(x, steps, float(raw), float(scaled), restarts, False)
            x = updated
