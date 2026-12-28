"""双切向叶冠 / Device products and forward or adjoint GMRES for distributed Jenkins contact."""

import numpy as np
import warp as wp
from scipy.linalg import norm
from scipy.sparse.linalg import LinearOperator
from warp.optim.linear import LinearOperator as WarpOperator
from warp.optim.linear import gmres
from warp.utils import array_inner

from ..forces.warp_jenkins import WarpReturn
from ..forces.warp_periodic import WarpPeriodic
from .distributed import JenkinsBalance, Linearization, PhaseGrid, rotate
from .warp_transfer import launch_transfer


@wp.kernel(enable_backward=False)
def _blocks(
    d: wp.array3d(dtype=wp.float64),
    left: wp.array(dtype=wp.float64),
    phase: wp.array(dtype=wp.float64),
    v: wp.array(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
    adjoint: int,
):
    i = wp.tid()
    n = d.shape[1]
    p, row = i // n, i % n
    value = left[i] * phase[0]
    for j in range(n):
        if adjoint == 0:
            value += d[p, row, j] * v[p * n + j]
        else:
            value += d[p, j, row] * v[p * n + j]
    out[i] = value


@wp.kernel(enable_backward=False)
def _transfer(
    re: wp.array3d(dtype=wp.float64),
    im: wp.array3d(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
    adjoint: int,
):
    # [DC, a1, b1, ...] represents a - i b. G^H conjugates and transposes.
    i = wp.tid()
    w = 2 * re.shape[0] - 1
    row, k = i // w, i % w
    h = (k + 1) // 2
    sign = wp.float64(0.0)
    other = int(0)
    if k > 0:
        sign = wp.float64(1.0)
        other = k + 1
        if k % 2 == 0:
            sign = wp.float64(-1.0)
            other = k - 1
    value = wp.float64(0.0)
    for j in range(re.shape[1]):
        u = x[j * w + k]
        v = x[j * w + other] * sign
        if adjoint == 0:
            value += re[h, row, j] * u + im[h, row, j] * v
        else:
            value += re[h, j, row] * u - im[h, j, row] * v
    out[i] = value


@wp.kernel(enable_backward=False)
def _add(
    product: wp.array(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
    z: wp.array(dtype=wp.float64),
    alpha: wp.float64,
    beta: wp.float64,
):
    i = wp.tid()
    value = alpha * (product[i] + x[i])
    if beta != wp.float64(0.0):
        value += beta * y[i]
    z[i] = value


def _upload(a):
    return wp.array(np.ascontiguousarray(a, dtype=np.float64), dtype=wp.float64)


class _Products:
    """One workspace per linearization. J = I + G (D + c grad^T)."""

    def __init__(self, g, local, angle, grad, correction, device, tiled=False):
        w = local.shape[1] // 3
        # Applying rotate to the rows of an identity gives the transposed rotation.
        rt = np.kron(np.eye(3), rotate(np.eye(w), angle))
        self.device = device
        self.tiled = tiled
        self.size = local.shape[0] * local.shape[1]
        with wp.ScopedDevice(device):
            self.d = _upload(rt @ local @ rt.T)
            self.g = g
            self.a = wp.empty(self.size, dtype=wp.float64)
            self.b = wp.empty_like(self.a)
            self.phase = wp.zeros(1, dtype=wp.float64)
            self.moving = grad is not None
            if self.moving:
                self.grad, self.c = _upload(grad.ravel()), _upload(correction.ravel())
            else:
                self.grad = self.c = wp.zeros_like(self.a)

    def _multiply(self, x, adjoint):
        if self.tiled:
            launch_transfer(self.g, x, self.a, adjoint)
        else:
            wp.launch(_transfer, self.size, inputs=[*self.g, x, self.a, int(adjoint)])

    def _apply(self, x, adjoint):
        if adjoint:
            self._multiply(x, True)
        v = self.a if adjoint else x
        left, right = (self.grad, self.c) if adjoint else (self.c, self.grad)
        if self.moving:
            array_inner(right, v, out=self.phase)
        wp.launch(_blocks, self.size, inputs=[self.d, left, self.phase, v, self.b, int(adjoint)])
        if adjoint:
            return self.b
        self._multiply(self.b, False)
        return self.a

    def operator(self, adjoint):
        def matvec(x, y, z, alpha, beta):
            product = self._apply(x, adjoint)
            wp.launch(_add, self.size, inputs=[product, x, y, z, alpha, beta])

        return WarpOperator((self.size, self.size), wp.float64, self.device, matvec)

    def apply(self, v, adjoint=False):
        if np.iscomplexobj(v) or not np.isfinite(v).all():
            raise ValueError("Use finite real coefficients")
        with wp.ScopedDevice(self.device):
            x = _upload(np.ravel(v))
            return np.ravel(v) + self._apply(x, adjoint).numpy()


class WarpLinearization(Linearization):
    """Linearization with device Jacobian products and an independent host residual."""

    def __init__(self, state, op, policy=None):
        self._products = op
        self._host = state
        self.policy = policy
        self._reference = state.jacobian
        jac = LinearOperator(
            state.jacobian.shape, matvec=op.apply, rmatvec=lambda v: op.apply(v, True), dtype=float
        )
        super().__init__(
            state.residual,
            jac,
            state.partials,
            state.orbit,
            state.force_jacobian,
            state.force_partials,
        )

    def solve(self, rhs, *, transpose=False, rtol=1e-10):
        if self.policy is not None:
            return self.policy.solve(
                self._host, self._solve_warp, rhs, transpose=transpose, rtol=rtol
            )
        return self._solve_warp(rhs, transpose=transpose, rtol=rtol)

    def _solve_warp(self, rhs, *, transpose=False, rtol=1e-10):
        if (
            np.shape(rhs) != self.residual.shape
            or np.iscomplexobj(rhs)
            or not np.isfinite(rhs).all()
            or not 0 < rtol < 1
        ):
            raise ValueError("Use finite real right-hand side shaped like q and 0 < rtol < 1")
        b = np.asarray(rhs, dtype=float).ravel()
        scale = norm(b)
        if scale == 0:
            return np.zeros_like(self.residual)
        if not np.isfinite(scale) or scale < np.finfo(float).tiny:
            raise ValueError("Rescale the right-hand side")
        op = self._products
        with wp.ScopedDevice(op.device):
            v = _upload(b / scale)
            x = wp.zeros_like(v)
            restart = min(16, b.size)
            _, error, tol = gmres(
                op.operator(transpose),
                v,
                x,
                restart=restart,
                maxiter=restart * 12,
                tol=float(rtol),
                atol=0.0,
                check_every=restart,
                use_graph=False,
            )
            result = x.numpy() * scale
        ref = self._reference.T if transpose else self._reference
        if (
            not np.isfinite([error, tol]).all()
            or error > tol
            or not np.isfinite(result).all()
            or not norm(ref @ result - b, check_finite=False) / scale <= 2 * rtol
        ):
            raise ArithmeticError("Unresolved Warp Jenkins tangent solve")
        return result.reshape(self.residual.shape)


class WarpJenkinsBalance(JenkinsBalance):
    """Sampled two-tangent contact. Use one instance per concurrent solve.

    With resident=True, Warp closes and projects full-period sliding histories.
    The host resolves normal events, checks closure and globalizes Newton.
    """

    def __init__(
        self,
        g,
        free,
        area,
        law,
        *,
        grid=PhaseGrid(),
        preload_offset=None,
        device="cuda:0",
        resident=False,
        tiled=False,
        fast_windows=False,
        policy=None,
    ):
        if law.method != "return":
            raise ValueError("Warp requires the sampled return method")
        if not isinstance(resident, bool) or not isinstance(tiled, bool):
            raise ValueError("Use boolean resident and tiled options")
        super().__init__(
            g, free, area, law, grid=grid, preload_offset=preload_offset, fast_windows=fast_windows
        )
        self.tiled = tiled
        self._backend = WarpPeriodic(device) if resident else WarpReturn(device)
        self.device = self._backend.device
        self.policy = policy
        if policy is not None:
            policy.bind(self)
        # One fixed set of port responses per frequency, shared by all Newton steps.
        self.g = self.g.copy()
        self.g.flags.writeable = False
        with wp.ScopedDevice(self.device):
            self._transfer = _upload(self.g.real), _upload(self.g.imag)

    @property
    def closure_fallbacks(self):
        """Number of device closure batches replayed with the original algorithm."""
        return getattr(self._backend, "fallbacks", 0)

    def _prepare(self, state, local, angle, grad, correction):
        op = _Products(self._transfer, local, angle, grad, correction, self.device, self.tiled)
        return WarpLinearization(state, op, self.policy)
