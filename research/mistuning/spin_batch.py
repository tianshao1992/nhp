"""旋转体快速装配 / Fixed topology, isotropic elasticity, cached Gauss gradients."""

from numbers import Integral

import numpy as np
from scipy import sparse

from research.mistuning.finite_spin import State
from research.mistuning.prestress import factor, gradients, stress


def _transpose(a):
    return a.swapaxes(-2, -1)


def _material(g, dv, mu, lam):
    """A_ai,bj = ∑q w_q g_ai g_bj. Reuse A for the two Lamé terms."""
    count, nq, width, _ = g.shape
    h = g.reshape(count, nq, 3 * width)
    a = (_transpose(h) @ (h * dv[..., None])).reshape(count, width, 3, width, 3)
    return lam * a + mu * a.swapaxes(2, 4), a


def _product(g, tensor):
    """∑q (∇Na·∇Nb) Tij with the quadrature index contracted before scattering."""
    count, nq, width, _ = g.shape
    gg = (g @ _transpose(g)).reshape(count, nq, width * width)
    block = _transpose(gg) @ tensor.reshape(count, nq, 9)
    return block.reshape(count, width, width, 3, 3).swapaxes(2, 3)


def _green(g, dv, F, thermal, young, poisson, mu, lam):
    """总拉格朗日 / Consistent Green strain and second Piola tangent, like finite_spin."""
    Ft = _transpose(F)
    strain = 0.5 * (Ft @ F - np.eye(3)) - thermal * np.eye(3)
    force = (g @ stress(strain, young, poisson)) * dv[..., None, None]
    k, _ = _material(g @ Ft, dv, mu, lam)
    k += _product(g, (F @ Ft) * (mu * dv[..., None, None]))
    return k, (force @ _transpose(g)).sum(axis=1), (force @ Ft).sum(axis=1)


def _spatial(g, dv, F, thermal, young, poisson, mu, lam):
    """当前构形 / Total Hencky stress and symmetric Jaumann tangent approximation.

    Use the first two terms of Theory Reference 3-98. The volume-rate term is
    unsymmetric and omitted. This is not the exact derivative of the log stress.
    """
    b, axes = np.linalg.eigh(F @ _transpose(F))
    if not np.all(b > 0):
        raise ValueError("Nonpositive principal stretch")
    strain = (axes * (0.5 * np.log(b))[..., None, :]) @ _transpose(axes)
    sigma = stress(strain - thermal * np.eye(3), young, poisson)
    sigma *= dv[..., None, None]
    force = g @ sigma
    k, a = _material(g, dv, mu, lam)
    # −2 σij δeik Dekj, e = sym(∇u). Four products, each with factor −1/2.
    count, nq, width, _ = g.shape
    h = _transpose(force.reshape(count, nq, -1)) @ g.reshape(count, nq, -1)
    k -= 0.5 * (h + _transpose(h)).reshape(count, width, 3, width, 3).swapaxes(2, 4)
    k -= 0.5 * _product(g, sigma)
    diag = mu * np.trace(a, axis1=2, axis2=4)
    diag += 0.5 * (force @ _transpose(g)).sum(axis=1)
    return k, diag, force.sum(axis=1)


def _default(x, cells):
    nodes, g, dv = zip(*gradients(x, cells))
    yield nodes[0], np.stack(g, axis=1), np.stack(dv, axis=1)


class Tangent:
    """Cache one reference mesh. Call with u [m] and thermal = α ΔT per Newton step.

    The optional quadrature(x, cells) yields (nodes, dN/dX, dV) groups with
    axis order (cell, point, node, xyz). Default rules match prestress.gradients.
    """

    def __init__(self, x, cells, *, young, poisson, law="green", quadrature=None, block=64):
        x, cells = np.asarray(x), np.asarray(cells)
        if x.ndim != 2 or x.shape[1] != 3 or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
            raise ValueError("Expected finite real (n,3) coordinates")
        if (
            cells.ndim != 2
            or not cells.size
            or cells.dtype.kind not in "iu"
            or cells.min() < 0
            or cells.max() >= len(x)
        ):
            raise ValueError("Expected nonempty zero-based connectivity")
        if not (0 < young < np.inf and -1 < poisson < 0.5) or law not in ("green", "log"):
            raise ValueError("Invalid material or kinematics")
        if not isinstance(block, Integral) or isinstance(block, bool) or block < 1:
            raise ValueError("Expected a positive integer block size")
        self.x = x.astype(float, copy=True)
        self.x.flags.writeable = False
        self.law = law
        mu = young / (2 * (1 + poisson))
        self.material = young, poisson, mu, 2 * mu * poisson / (1 - 2 * poisson)
        self.blocks = []
        pairs = []
        for nodes, g, dv in (quadrature or _default)(self.x, cells):
            nodes = nodes.astype(np.int64, copy=True)
            if (
                g.shape != (*dv.shape, nodes.shape[1], 3)
                or len(g) != len(nodes)
                or not np.all(dv > 0)
                or not np.isfinite(g).all()
            ):
                raise ValueError("Invalid quadrature geometry")
            for start in range(0, len(nodes), block):
                sl = slice(start, start + block)
                self.blocks.append((nodes[sl], g[sl], dv[sl]))
            pairs.append((nodes[:, :, None] * len(x) + nodes[:, None, :]).ravel())
        # Store one index per 3×3 node pair instead of 9 scalar scatter indices.
        key, index = np.unique(np.concatenate(pairs), return_inverse=True)
        self.index = index.astype(np.int32 if len(key) < 2**31 else np.int64)
        rows, self.columns = np.divmod(key, len(x))
        self.indptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=len(x)))]

    def __call__(self, u, thermal=0.0):
        u = np.asarray(u)
        if (
            u.shape != self.x.shape
            or u.dtype.kind not in "iuf"
            or not np.isfinite(u).all()
            or not np.isfinite(thermal)
        ):
            raise ValueError("Invalid displacement or thermal strain")
        data = np.zeros((len(self.columns), 3, 3))
        internal = np.zeros_like(self.x)
        start = 0
        for nodes, g, dv in self.blocks:
            F = np.eye(3) + _transpose(u[nodes])[:, None] @ g
            jac = np.linalg.det(F)
            if not np.all(jac > 0):
                raise ValueError("Nonpositive deformation Jacobian")
            if self.law == "green":
                k, diag, f = _green(g, dv, F, thermal, *self.material)
            else:
                k, diag, f = _spatial(g @ np.linalg.inv(F), dv * jac, F, thermal, *self.material)
            for i in range(3):
                k[:, :, i, :, i] += diag
            stop = start + diag.size
            ids = self.index[start:stop].reshape(diag.shape)
            np.add.at(data, ids, k.swapaxes(2, 3))
            np.add.at(internal, nodes, f)
            start = stop
        k = sparse.bsr_matrix((data, self.columns, self.indptr), shape=(u.size, u.size))
        return k.tocsr(), internal.ravel()


def equilibrium(
    tangent,
    mass,
    trace,
    *,
    speed,
    thermal=0.0,
    steps=2,
    solver="scipy",
    limit=12,
    tol=1e-8,
    predictor=True,
    axis=2,
    load=None,
):
    """Advance centrifugal acceleration and thermal strain using a fixed real trace."""
    x = tangent.x
    if (
        axis not in (0, 1, 2)
        or not np.isfinite([speed, thermal, tol]).all()
        or tol <= 0
        or any(not isinstance(j, Integral) or isinstance(j, bool) or j < 1 for j in (steps, limit))
        or np.iscomplexobj(trace)
        or np.iscomplexobj(mass)
        or mass.shape != (x.size, x.size)
        or trace.shape[0] != x.size
    ):
        raise ValueError("Invalid rotating problem")
    plane = np.ones(3)
    plane[axis] = 0
    soft = speed**2 * mass @ sparse.diags(np.tile(plane, len(x)))
    external = soft @ x.ravel()
    if load is not None:
        load = np.asarray(load)
        if (
            load.dtype.kind not in "iuf"
            or load.shape not in (x.shape, (x.size,))
            or not np.isfinite(load).all()
        ):
            raise ValueError("Invalid dead load")
        external += load.ravel()
    u = np.zeros_like(x)
    history = []
    if predictor:
        previous, _ = tangent(u)
    for step in range(1, steps + 1):
        a = step / steps
        residuals = []
        for it in range(limit):
            k, force = tangent(u, a * thermal)
            k -= a * soft
            r = trace.T @ (force - a * (external + soft @ u.ravel()))
            norm = np.linalg.norm(r)
            if not it:
                scale = max(norm, np.linalg.norm(a * (trace.T @ external)), 1.0)
            residuals.append(float(norm / scale))
            if residuals[-1] <= tol:
                break
            jac = previous if predictor and not it else k
            with factor(trace.T @ jac @ trace, solver) as solve:
                u -= (trace @ solve(r)).reshape(x.shape)
        else:
            raise ArithmeticError(f"Step {step} failed: {residuals}")
        previous = k
        history.append(residuals)
    return State(u, k, history)
