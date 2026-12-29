"""FP64 sampled Jenkins contacts. Warp is imported only by this opt-in module."""

import numpy as np
import warp as wp
from warp.optim.linear import LinearOperator, gmres

from ..forces import Friction
from ..forces.analytic.fourier import sampled_basis
from .receptance import _pairs


@wp.kernel
def _synthesis(
    b: wp.array2d(dtype=wp.float64), x: wp.array(dtype=wp.float64), u: wp.array2d(dtype=wp.float64)
):
    t, i = wp.tid()
    total = wp.float64(0.0)
    for k in range(b.shape[1]):
        total += b[t, k] * x[k * u.shape[1] + i]
    u[t, i] = total


@wp.kernel
def _analysis(
    p: wp.array2d(dtype=wp.float64),
    f: wp.array2d(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
):
    k, i = wp.tid()
    total = wp.float64(0.0)
    for t in range(p.shape[1]):
        total += p[k, t] * f[t, i]
    out[k * f.shape[1] + i] = total


@wp.kernel
def _bounds(
    u: wp.array2d(dtype=wp.float64),
    params: wp.array2d(dtype=wp.float64),
    bounds: wp.array2d(dtype=wp.float64),
    f: wp.array2d(dtype=wp.float64),
    slope: wp.array2d(dtype=wp.float64),
):
    t, j = wp.tid()
    n = u.shape[0]
    i = 2 * j
    kx, ky, n0, mu = params[j, 0], params[j, 1], params[j, 2], params[j, 3]
    trial = n0 + ky * u[t, i + 1]
    zero = wp.float64(0.0)
    normal = wp.max(zero, trial)
    slope[t, j] = ky if trial > zero else zero
    f[t, i + 1] = normal - wp.max(zero, n0)
    origin = kx * (u[t, i] - u[0, i])
    bounds[t, j] = -mu * normal - origin
    bounds[t + n, j] = mu * normal - origin


@wp.func
def _clip_index(b: wp.array2d(dtype=wp.float64), j: int, idx: int, t: int, n: int):
    if b[idx, j] < b[t, j]:
        return t
    if b[idx, j] > b[t + n, j]:
        return t + n
    return idx


@wp.kernel
def _period(b: wp.array2d(dtype=wp.float64), edges: wp.array3d(dtype=wp.int32)):
    # Carry both ends of the interval around one cycle, then replay its midpoint.
    j = wp.tid()
    n = edges.shape[0]
    lo = int(0)
    hi = int(n)
    for t in range(1, n):
        lo = _clip_index(b, j, lo, t, n)
        hi = _clip_index(b, j, hi, t, n)
    offset = wp.float64(0.5) * (b[lo, j] + b[hi, j])
    for t in range(n):
        if offset <= b[t, j]:
            lo = t
            hi = t
            offset = b[t, j]
        elif offset >= b[t + n, j]:
            lo = t + n
            hi = t + n
            offset = b[t + n, j]
        edges[t, j, 0] = lo
        edges[t, j, 1] = hi


@wp.kernel
def _shear(
    u: wp.array2d(dtype=wp.float64),
    params: wp.array2d(dtype=wp.float64),
    edges: wp.array3d(dtype=wp.int32),
    f: wp.array2d(dtype=wp.float64),
    slope: wp.array2d(dtype=wp.float64),
    tangent: int,
):
    # Tangent: keep the edges selected by the base state and differentiate their limits.
    t, j = wp.tid()
    n = u.shape[0]
    i = 2 * j
    kx, ky, n0, mu = params[j, 0], params[j, 1], params[j, 2], params[j, 3]
    shear = wp.float64(0.0)
    for e in range(2):
        edge = edges[t, j, e]
        r = edge % n
        normal = wp.max(wp.float64(0.0), n0 + ky * u[r, i + 1])
        if tangent != 0:
            normal = slope[r, j] * u[r, i + 1]
        limit = mu * normal
        shear += kx * (u[t, i] - u[r, i]) + (-limit if edge < n else limit)
    f[t, i] = wp.float64(0.5) * shear
    if tangent != 0:
        f[t, i + 1] = slope[t, j] * u[t, i + 1]


@wp.kernel
def _product(
    blocks: wp.array3d(dtype=wp.float64),
    v: wp.array(dtype=wp.float64),
    df: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
    z: wp.array(dtype=wp.float64),
    alpha: wp.float64,
    beta: wp.float64,
):
    h, i = wp.tid()
    start = h * blocks.shape[1]
    acc = v[start + i]
    for j in range(blocks.shape[2]):
        acc += blocks[h, i, j] * df[start + j]
    value = alpha * acc
    if beta != wp.float64(0.0):
        value += beta * y[start + i]
    z[start + i] = value


class WarpContact:
    """Reusable sampled AFT and exact active-history JVP for coupled (x,y) pairs.

    Each Friction element acts on a disjoint, consecutive pair (2*j, 2*j+1).
    Coefficients are complex a-i*b with a real DC row. Parameters are copied at
    construction. This object owns mutable scratch arrays, use one per concurrent solve.
    """

    def __init__(self, laws, config, *, device="cuda:0"):
        laws = tuple(laws)
        if not laws or config.derivatives != "analytic":
            raise ValueError("Expected coupled analytic AFT friction")
        params = []
        for j, law in enumerate(laws):
            if (
                type(law) is not Friction
                or law.integration != "aft"
                or law.a0 is not None
                or tuple(law.DOF) != (2 * j, 2 * j + 1)
            ):
                raise ValueError("Expected analytic AFT Friction on consecutive coupled ports")
            row = [float(v) for v in (law.kx, law.ky, law.n0, law.mu)]
            if not np.isfinite(row).all() or min(row[0], row[1], row[3]) < 0:
                raise ValueError("Require finite parameters and nonnegative stiffness and friction")
            params.append(row)
        self.device = wp.get_device(device)
        self.nh, self.n = config.harmonics + 1, 2 * len(laws)
        self.nt = config.samples
        self.shape = (self.nh, self.n)
        self.size = 2 * self.nh * self.n
        b, p = sampled_basis(self.nh, self.nt)
        self.basis = self._upload(b)
        self.project = self._upload(p)
        self.params = self._upload(params)

        def empty(*shape):
            return wp.empty(shape, dtype=wp.float64, device=self.device)

        self.u = empty(self.nt, self.n)
        self.f = empty(self.nt, self.n)
        self.bounds = empty(2 * self.nt, len(laws))
        self.slope = empty(self.nt, len(laws))
        self.edges = wp.empty((self.nt, len(laws), 2), dtype=wp.int32, device=self.device)
        self.coeff = empty(self.size)

    def _upload(self, x):
        return wp.array(
            np.array(x, dtype=np.float64, order="C", copy=True),
            dtype=wp.float64,
            device=self.device,
        )

    def _check(self, d):
        d = np.asarray(d, complex)
        if d.shape != self.shape or not np.isfinite(d).all() or d[0].imag.any():
            raise ValueError(f"Require finite phasors {self.shape} with real DC")
        return d

    def _phasor(self, x):
        a, b = x.reshape(self.nh, 2, self.n).transpose(1, 0, 2)
        return a - 1j * b

    def _run(self, kernel, dim, *arrays):
        wp.launch(kernel, dim=dim, inputs=list(arrays), device=self.device)

    def _action(self, x, tangent):
        dim = (self.nt, self.n // 2)
        self._run(_synthesis, (self.nt, self.n), self.basis, x, self.u)
        if not tangent:
            self._run(_bounds, dim, self.u, self.params, self.bounds, self.f, self.slope)
            self._run(_period, self.n // 2, self.bounds, self.edges)
        self._run(_shear, dim, self.u, self.params, self.edges, self.f, self.slope, int(tangent))
        self._run(_analysis, (2 * self.nh, self.n), self.project, self.f, self.coeff)

    def _host(self, x, tangent=False):
        self._action(self._upload(x), tangent)
        result = self.coeff.numpy().copy()
        if not np.isfinite(result).all():
            raise ArithmeticError("Non-finite Warp force or product")
        return result

    def evaluate(self, d, direction=None):
        """Return F(d), optionally paired with F'(d) direction at fixed active indices."""
        force = self._phasor(self._host(_pairs(self._check(d))))
        if direction is None:
            return force
        change = self._host(_pairs(self._check(direction)), True)
        return force, self._phasor(change)

    def solve(self, G, g, *, initial=None, max_err=1e-10):
        """Local Newton solve of d + G F(d) = g with Warp GMRES, no dense fallback.

        Only the small port vectors cross the host boundary for Newton globalization.
        Inner Krylov vectors, Fourier maps, history, JVP and G blocks stay on device.
        """
        G = np.asarray(G, complex)
        if G.shape != (*self.shape, self.n) or not np.isfinite(G).all() or G[0].imag.any():
            raise ValueError("Require finite receptances (H+1,n,n) with real DC")
        if not 0 < max_err < np.inf:
            raise ValueError("Require finite positive max_err")
        free = _pairs(self._check(g))
        x = free.copy() if initial is None else _pairs(self._check(initial))
        blocks = np.block([[G.real, G.imag], [-G.imag, G.real]])
        device_blocks = self._upload(blocks)

        def matvec(v, y, z, alpha, beta):
            self._action(v, True)
            self._run(
                _product, (self.nh, 2 * self.n), device_blocks, v, self.coeff, y, z, alpha, beta
            )

        def residual(x):
            f = self._host(x)
            r = x + (blocks @ f.reshape(self.nh, 2 * self.n, 1)).ravel() - free
            if not np.isfinite(r).all():
                raise ArithmeticError("Non-finite port residual")
            return r, f

        operator = LinearOperator((self.size, self.size), wp.float64, self.device, matvec)
        r, f = residual(x)
        for step in range(13):
            if np.max(abs(r)) <= max_err:
                return self._phasor(x), self._phasor(f)
            if step == 12:
                break
            # Every GMRES action reuses the *same* base history until line search.
            norm = np.linalg.norm(r)
            rhs = self._upload(r)
            update = wp.zeros_like(rhs)
            restart = min(16, self.size)
            _, err, tol = gmres(
                operator,
                rhs,
                update,
                tol=1e-10,
                atol=0.0,
                restart=restart,
                maxiter=restart * 6,
                check_every=restart,
                use_graph=False,
            )
            delta = update.numpy()
            if not np.isfinite(delta).all() or not np.isfinite(err) or err > tol:
                raise ArithmeticError(f"Warp GMRES residual {err:.3g} exceeds {tol:.3g}")
            for j in range(9):
                alpha = 0.5**j
                trial = x - alpha * delta
                trial[self.n : 2 * self.n] = 0.0
                defect, force = residual(trial)
                if np.linalg.norm(defect) <= (1 - 1e-4 * alpha) * norm:
                    x, r, f = trial, defect, force
                    break
            else:
                raise ArithmeticError("No decreasing Warp Newton step")
        raise ArithmeticError(f"Warp Newton residual {np.max(abs(r)):.3g} exceeds {max_err:.3g}")
