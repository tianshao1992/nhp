"""Full-period sliding contact. Keep trial cycles and phase tangents on the device."""

import numpy as np
import warp as wp

from .jenkins import _pair_seed
from .warp_jenkins import WarpReturn, _cycle, _norm, _sweep


@wp.func
def _advance(
    e: wp.array3d(dtype=wp.float64),
    r: wp.array2d(dtype=wp.float64),
    i: int,
    start: wp.vec2d,
):
    # Trial closures need only the end offset, not the intermediate shear history.
    c = start
    for j in range(r.shape[1]):
        a = wp.vec2d(e[i, 0, j], e[i, 1, j])
        t = a + c
        c = t * wp.min(wp.float64(1.0), r[i, j] / wp.max(_norm(t), wp.float64(1e-100))) - a
    return c


@wp.func
def _maximum(v: wp.vec2d):
    return wp.max(wp.abs(v[0]), wp.abs(v[1]))


@wp.kernel(enable_backward=False)
def _close(
    e: wp.array3d(dtype=wp.float64),
    r: wp.array2d(dtype=wp.float64),
    seed: wp.array(dtype=wp.vec2d),
    offset: wp.array(dtype=wp.vec2d),
):
    i = wp.tid()
    c = seed[i]
    h = wp.float64(1e-6)
    zero = wp.float64(0.0)
    # A short device path. Weak contraction or an unsafe inverse goes to the
    # original host pseudoinverse from the original seed, never a looser test.
    for k in range(8):
        end = _advance(e, r, i, c)
        gap = end - c
        defect = _maximum(gap)
        if defect < wp.float64(1e-10):
            break
        if k == 0:
            c = end
        else:
            a = wp.vec2d(h, zero)
            b = wp.vec2d(zero, h)
            u = (a - (_advance(e, r, i, c + a) - end)) / h
            v = (b - (_advance(e, r, i, c + b) - end)) / h
            det = u[0] * v[1] - u[1] * v[0]
            if wp.abs(det) <= wp.float64(1e-6) * (wp.dot(u, u) + wp.dot(v, v)):
                break
            trial = c + wp.vec2d(gap[0] * v[1] - gap[1] * v[0], u[0] * gap[1] - u[1] * gap[0]) / det
            c = end
            if _maximum(_advance(e, r, i, trial) - trial) < wp.float64(0.9) * defect:
                c = trial
    offset[i] = c


@wp.kernel(enable_backward=False)
def _project(
    transform: wp.array2d(dtype=wp.float64),
    shear: wp.array3d(dtype=wp.float64),
    offset: wp.array(dtype=wp.vec2d),
    end: wp.array(dtype=wp.vec2d),
    slip: wp.array(dtype=wp.int32),
    result: wp.array2d(dtype=wp.float64),
):
    i, k = wp.tid()
    width = transform.shape[0]
    value = wp.float64(0.0)
    for j in range(transform.shape[1]):
        value += shear[i, k // width, j] * transform[k % width, j]
    result[i, k] = value
    if k == 0:
        result[i, 2 * width] = _maximum(end[i] - offset[i])
        result[i, 2 * width + 1] = wp.float64(slip[i])


@wp.kernel(enable_backward=False)
def _project_columns(
    transform: wp.array2d(dtype=wp.float64),
    dt: wp.array4d(dtype=wp.float64),
    flags: wp.array(dtype=wp.int32),
    projected: wp.array3d(dtype=wp.float64),
):
    # Append the final two shear rows and the switch flag for the host closure.
    i, row, k = wp.tid()
    width = transform.shape[0]
    axis = row // width
    value = wp.float64(0.0)
    for j in range(transform.shape[1]):
        value += transform[row % width, j] * dt[i, j, axis, k]
    projected[i, row, k] = value
    if row % width == 0:
        projected[i, 2 * width + axis, k] = dt[i, dt.shape[1] - 1, axis, k]
    if row == 0:
        projected[i, 2 * width + 2, k] = wp.float64(flags[i])


class WarpPeriodic(WarpReturn):
    """Accelerate full-period sliding points. Use WarpReturn for open arcs."""

    def __init__(self, device):
        super().__init__(device)
        self.fallbacks = 0

    def full_period(self, elastic, radius, transform, dx, mu, tol):
        """Return projected force and optional projected derivatives, or request a replay."""
        n, m = radius.shape
        w = transform.shape[0]
        seed = _pair_seed(elastic, radius)
        with wp.ScopedDevice(self.device):
            e = wp.array(np.ascontiguousarray(elastic))
            r = wp.array(np.ascontiguousarray(radius))
            basis = wp.array(np.ascontiguousarray(transform))
            offset = wp.empty(n, dtype=wp.vec2d)
            end = wp.empty_like(offset)
            shear = wp.empty(elastic.shape, dtype=wp.float64)
            slip = wp.empty(n, dtype=wp.int32)
            force = wp.empty((n, 2 * w + 2), dtype=wp.float64)
            wp.launch(_close, n, inputs=[e, r, wp.array(seed, dtype=wp.vec2d)], outputs=[offset])
            wp.launch(_cycle, n, inputs=[e, r, offset], outputs=[shear, end, slip])
            wp.launch(
                _project, (n, 2 * w), inputs=[basis, shear, offset, end, slip], outputs=[force]
            )
            result = force.numpy()
            defect = result[:, -2]
            if not np.isfinite(result).all() or not np.all(defect < 1e-10):
                self.fallbacks += 1
                return None
            jac = bad = None
            if dx is not None:
                p = dx.shape[-1]
                dt = wp.empty((n, m, 2, p + 2), dtype=wp.float64)
                flags = wp.empty(n, dtype=wp.int32)
                wp.launch(
                    _sweep,
                    (n, p + 2),
                    inputs=[e, r, shear, wp.array(dx), float(mu), wp.array(tol), 1],
                    outputs=[dt, flags],
                )
                out = wp.empty((n, 2 * w + 3, p + 2), dtype=wp.float64)
                wp.launch(
                    _project_columns, (n, 2 * w, p + 2), inputs=[basis, dt, flags], outputs=[out]
                )
                data = out.numpy()
                if not np.isfinite(data).all():
                    self.fallbacks += 1
                    return None
                # For each point the initial derivative is constant in time:
                # P(A + B C) = P(A) + P(B) C. Solve only the final 2x2 system here.
                last = data[:, -3:-1]
                system = np.eye(2) - last[:, :, p:]
                bad = data[:, -1, 0].astype(bool)
                bad |= np.linalg.svd(system, compute_uv=False)[:, -1] < 1e-8
                system[bad] = np.eye(2)
                initial = np.linalg.solve(system, last[:, :, :p])
                jac = data[:, :-3, :p] + data[:, :-3, p:] @ initial
        return result[:, :-2].reshape(n, 2, w), defect, result[:, -1].astype(bool), jac, bad
