"""Matrix-free static T4 elasticity. Import this module only with the Warp extra."""

from numbers import Integral, Real

import numpy as np
import warp as wp
from scipy.linalg import norm
from warp.optim.linear import LinearOperator, cg

from .assembly import _mesh
from .pcg import PCGResult
from .warp import _supports


@wp.kernel
def _scale(y: wp.array(dtype=wp.float64), z: wp.array(dtype=wp.float64), beta: wp.float64):
    i = wp.tid()
    z[i] = beta * y[i]


@wp.kernel
def _elastic(
    elements: wp.array(dtype=wp.vec4i),
    dofs: wp.array(dtype=wp.vec3i),
    grad: wp.array2d(dtype=wp.vec3d),
    volume: wp.array(dtype=wp.float64),
    lam: wp.float64,
    mu: wp.float64,
    u: wp.array(dtype=wp.float64),
    alpha: wp.float64,
    out: wp.array(dtype=wp.float64),
):
    e = wp.tid()
    nodes = elements[e]
    du = wp.mat33d()
    for i in range(4):
        index = dofs[nodes[i]]
        value = wp.vec3d()
        for j in range(3):
            if index[j] >= 0:
                value[j] = u[index[j]]
        du += wp.outer(value, grad[e, i])
    pressure = lam * wp.trace(du)
    shear = mu * (du + wp.transpose(du))
    for i in range(4):
        index = dofs[nodes[i]]
        g = grad[e, i]
        f = (alpha * volume[e]) * (pressure * g + shear * g)
        for j in range(3):
            if index[j] >= 0:
                wp.atomic_add(out, index[j], f[j])


class WarpT4:
    """Isotropic T4 stiffness on free DOFs, with device-resident Jacobi PCG.

    Use a connected solid with no internal mechanisms. fixed lists zero-based
    scalar displacement indices in node-major xyz order with prescribed value
    zero. A rank check on the rigid modes of each component cannot certify stability.
    matvec and solve take host vectors ordered by free and return host results.
    """

    def __init__(self, x, cells, fixed, *, young, poisson, device="cuda:0"):
        for v in (young, poisson):
            if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v):
                raise ValueError("Expected finite real material constants")
        if not (young > 0 and -1 < poisson < 0.5):
            raise ValueError("Require young > 0 and -1 < poisson < 0.5")
        x, cells = _mesh(x, cells, 4)
        if x.size > np.iinfo(np.int32).max:
            raise ValueError("Expected 32-bit displacement indices")
        self.free = np.flatnonzero(~_supports(x, cells, fixed))
        self.free.flags.writeable = False
        indices = np.full(x.size, -1, dtype=np.int32)
        indices[self.free] = np.arange(len(self.free), dtype=np.int32)
        self.mu = float(young) / (2 * (1 + float(poisson)))
        self.lam = 2 * self.mu * float(poisson) / (1 - 2 * float(poisson))

        edges = x[cells[:, 1:]] - x[cells[:, :1]]
        vol = np.linalg.det(edges) / 6
        grad = np.empty((len(cells), 4, 3))
        grad[:, 1:] = np.linalg.inv(edges).transpose(0, 2, 1)
        grad[:, 0] = -grad[:, 1:].sum(axis=1)
        # K_ii = V [mu ||grad N_i||² I + (lambda + mu) grad N_i grad N_i^T].
        squared = grad**2
        local = self.mu * squared.sum(axis=2, keepdims=True) + (self.lam + self.mu) * squared
        diagonal = np.zeros_like(x)
        np.add.at(diagonal, cells, vol[:, None, None] * local)
        diag = diagonal.ravel()[self.free]
        if not (np.isfinite(diag) & (diag > 0)).all():
            raise ArithmeticError("Invalid Jacobi diagonal")
        self.scale = 1 / np.sqrt(diag)

        self.device = wp.get_device(device)
        with wp.ScopedDevice(self.device):
            self._cells = wp.array(cells, dtype=wp.vec4i)
            self._dofs = wp.array(indices.reshape(-1, 3), dtype=wp.vec3i)
            self._grad = wp.array(grad, dtype=wp.vec3d)
            self._volume = wp.array(vol, dtype=wp.float64)
            self._inverse = wp.array(1 / diag, dtype=wp.float64)

    def _apply(self, x, y, z, alpha, beta):
        # Warp uses z = alpha K x + beta y and may alias z and y.
        if beta == 0:
            z.zero_()
        else:
            wp.launch(_scale, len(self.free), inputs=[y, z, beta], device=self.device)
        wp.launch(
            _elastic,
            len(self._cells),
            inputs=[
                self._cells,
                self._dofs,
                self._grad,
                self._volume,
                self.lam,
                self.mu,
                x,
                alpha,
                z,
            ],
            device=self.device,
        )

    def _vector(self, x):
        x = np.asarray(x)
        if x.shape != self.free.shape or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
            raise ValueError("Expected a finite real vector of free DOFs")
        return np.ascontiguousarray(x, dtype=np.float64)

    def matvec(self, u):
        """Apply the constrained stiffness without forming element matrices or global CSR."""
        v = wp.array(self._vector(u), dtype=wp.float64, device=self.device)
        result = wp.empty_like(v)
        self._apply(v, result, result, 1.0, 0.0)
        return result.numpy().copy()

    def solve(self, b, *, rtol=1e-8, maxiter=1500):
        """Check both true residuals after CG. Inspect PCGResult.converged before using x."""
        if isinstance(maxiter, bool) or not isinstance(maxiter, Integral) or maxiter < 1:
            raise ValueError("Expected positive iteration budget")
        if not isinstance(rtol, Real) or not 0 < rtol < 1:
            raise ValueError("Expected 0 < rtol < 1")
        b = self._vector(b)
        if not b.any():
            return PCGResult(np.zeros_like(b), 0, 0.0, 0.0, 0, True)
        nb, ns = norm(b), norm(self.scale * b)
        if not (0 < min(nb, ns) <= max(nb, ns) < np.inf):
            raise ArithmeticError("Rescale the load before solving")
        # ||D^-1/2 r|| <= max(scale) ||r||. Warp monitors only the unscaled norm.
        target = rtol * min(1.0, ns / nb / self.scale.max())
        with wp.ScopedDevice(self.device):
            rhs = wp.array(b / nb, dtype=wp.float64)
            x = wp.zeros_like(rhs)
            operator = LinearOperator((len(b), len(b)), wp.float64, self.device, self._apply)
            steps, _, _ = cg(
                operator, rhs, x, M=self._inverse, tol=target, atol=0.0, maxiter=int(maxiter)
            )
            wp.launch(_scale, len(b), inputs=[x, x, nb], device=self.device)
            product = wp.empty_like(x)
            self._apply(x, product, product, 1.0, 0.0)
            residual = b - product.numpy()
            solution = x.numpy().copy()
        if not (np.isfinite(residual).all() and np.isfinite(solution).all()):
            raise ArithmeticError("Non-finite PCG result")
        raw = float(norm(residual) / nb)
        scaled = float(norm(self.scale * residual) / ns)
        return PCGResult(solution, steps, raw, scaled, 0, bool(max(raw, scaled) <= rtol))
