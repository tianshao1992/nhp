"""T4/H8 受约束静力学 / Resident double-precision Warp BSR and Jacobi PCG."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import warp as wp
from scipy.linalg import norm
from warp.optim.linear import cg, preconditioner
from warp.sparse import bsr_mv
from warp.utils import array_inner

from .assembly import _mesh
from .warp import _blocks, _supports


@wp.kernel(enable_backward=False)
def _constrain(
    offsets: wp.array(dtype=wp.int32),
    cols: wp.array(dtype=wp.int32),
    values: wp.array(dtype=wp.mat33d),
    fixed: wp.array(dtype=wp.int32),
):
    # P K P + I - P, preserving both symmetry and the node block layout.
    row = wp.tid()
    for block in range(offsets[row], offsets[row + 1]):
        col = cols[block]
        a = values[block]
        for i in range(3):
            for j in range(3):
                if fixed[3 * row + i] != 0 or fixed[3 * col + j] != 0:
                    a[i, j] = wp.float64(0.0)
                    if row == col and i == j:
                        a[i, j] = wp.float64(1.0)
        values[block] = a


@wp.kernel(enable_backward=False)
def _scale(v: wp.array(dtype=wp.vec3d), factor: wp.float64):
    i = wp.tid()
    v[i] = v[i] * factor


@dataclass(frozen=True)
class StaticResult:
    x: np.ndarray
    iterations: int
    residual: float


class WarpStatic:
    """Assemble K once, reuse its constrained BSR and Jacobi inverse on the chosen device.

    Zero-based node-major xyz DOFs. Each solid must be connected through faces
    and SPD after homogeneous constraints. No host copy of the physical matrix.
    """

    def __init__(self, x, cells, fixed, *, young, poisson, device="cuda:0"):
        cells = np.asarray(cells)
        if cells.ndim != 2 or cells.shape[1] not in (4, 8):
            raise ValueError("Expected T4 or H8 cells")
        x, cells = _mesh(x, cells, cells.shape[1])
        self._fixed = _supports(x, cells, fixed)
        for value in (young, poisson):
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError("Expected real finite material parameters")
        if not young > 0 or not -1 < poisson < 0.5:
            raise ValueError("Require young > 0 and -1 < poisson < 0.5")
        if not isinstance(device, str) or not (
            device in ("cpu", "cuda") or device.startswith("cuda:") and device[5:].isdecimal()
        ):
            raise ValueError("Expected cpu, cuda or cuda:<index>")
        mu = float(young) / (2 * (1 + float(poisson)))
        lam = 2 * mu * float(poisson) / (1 - 2 * float(poisson))
        if not np.isfinite([lam, mu]).all() or mu <= 0:
            raise ValueError("Unrepresentable Lamé parameters")
        _, k = _blocks(x, cells, lam, mu, None, device=device)
        with wp.ScopedDevice(k.device):
            mask = wp.array(self._fixed.astype(np.int32), dtype=wp.int32)
            wp.launch(_constrain, dim=len(x), inputs=[k.offsets, k.columns, k.values, mask])
            self._k = k
            self._m = preconditioner(k, "diag")

    def solve(self, load, *, rtol=1e-8, maxiter=1500):
        """Zero initial guess. Ignore loads on supports and verify the free equations."""
        if (
            not isinstance(maxiter, Integral)
            or isinstance(maxiter, bool)
            or maxiter <= 0
            or not isinstance(rtol, Real)
            or not 0 < rtol < 1
        ):
            raise ValueError("Require 0 < rtol < 1 and a positive integer maxiter")
        load = np.asarray(load)
        if load.shape != self._fixed.shape or load.dtype.kind not in "iuf":
            raise ValueError("Expected one real load vector in full node-major xyz order")
        b = load.astype(np.float64)
        if not np.isfinite(b).all():
            raise ValueError("Require a finite load")
        b[self._fixed] = 0
        scale = norm(b)
        if scale == 0:
            return StaticResult(b, 0, 0.0)
        if not np.isfinite(scale) or scale < np.finfo(float).tiny:
            raise ValueError("Unrepresentable load norm")
        with wp.ScopedDevice(self._k.device):
            rhs = wp.array((b / scale).reshape(-1, 3), dtype=wp.vec3d)
            x = wp.zeros_like(rhs)
            n, _, _ = cg(
                self._k, rhs, x, M=self._m, tol=float(rtol), atol=0.0, maxiter=int(maxiter)
            )
            # Scale once on device. Check the returned solution against the actual load.
            wp.launch(_scale, dim=x.size, inputs=[x, wp.float64(scale)])
            defect = wp.array(b.reshape(-1, 3), dtype=wp.vec3d)
            bsr_mv(self._k, x, y=defect, beta=-1.0)
            wp.launch(_scale, dim=x.size, inputs=[defect, wp.float64(1.0 / scale)])
            residual = np.sqrt(array_inner(defect, defect))
            solution = x.numpy().ravel().copy()
            if not np.isfinite(solution).all() or np.any(solution[self._fixed]):
                raise ArithmeticError("Invalid displacement on the constrained system")
        if not np.isfinite(residual) or residual > rtol:
            raise ArithmeticError(f"Warp PCG failed after {n} iterations, true residual={residual}")
        return StaticResult(solution, n, float(residual))
