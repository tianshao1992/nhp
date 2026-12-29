"""双切向离散返回 / Double-precision Warp sweeps for the sampled Jenkins disk."""

import numpy as np
import warp as wp


@wp.func
def _norm(v: wp.vec2d):
    # Scaled hypot avoids squaring large dimensional forces.
    scale = wp.max(wp.abs(v[0]), wp.abs(v[1]))
    if scale > wp.float64(0.0):
        return scale * wp.length(v / scale)
    return wp.float64(0.0)


@wp.kernel(enable_backward=False)
def _cycle(
    e: wp.array3d(dtype=wp.float64),
    radius: wp.array2d(dtype=wp.float64),
    offset: wp.array(dtype=wp.vec2d),
    shear: wp.array3d(dtype=wp.float64),
    end: wp.array(dtype=wp.vec2d),
    slipped: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    c = offset[i]
    slide = int(0)
    for j in range(radius.shape[1]):
        elastic = wp.vec2d(e[i, 0, j], e[i, 1, j])
        trial = elastic + c
        length = _norm(trial)
        r = radius[i, j]
        t = trial * wp.min(wp.float64(1.0), r / wp.max(length, wp.float64(1.0e-100)))
        if r > wp.float64(0.0) and length - r > wp.float64(1.0e-9):
            slide = 1
        shear[i, 0, j] = t[0]
        shear[i, 1, j] = t[1]
        c = t - elastic
    end[i] = c
    slipped[i] = slide


@wp.kernel(enable_backward=False)
def _sweep(
    e: wp.array3d(dtype=wp.float64),
    radius: wp.array2d(dtype=wp.float64),
    shear: wp.array3d(dtype=wp.float64),
    dx: wp.array4d(dtype=wp.float64),
    mu: wp.float64,
    tol: wp.array(dtype=wp.float64),
    periodic: int,
    dt: wp.array4d(dtype=wp.float64),
    bad: wp.array(dtype=wp.int32),
):
    # Each column differentiates one path. Two extra columns track the initial force.
    i, k = wp.tid()
    m = radius.shape[1]
    p = dx.shape[3]
    row = wp.min(i, dx.shape[0] - 1)
    z = wp.vec2d()
    if k == p:
        z[0] = wp.float64(1.0)
    if k == p + 1:
        z[1] = wp.float64(1.0)
    switch = int(0)
    prev = int(m - 1)
    for j in range(m):
        if periodic == 0 and (j == 0 or j == m - 1):
            z = wp.vec2d()
        else:
            trial = wp.vec2d(
                e[i, 0, j] + (shear[i, 0, prev] - e[i, 0, prev]),
                e[i, 1, j] + (shear[i, 1, prev] - e[i, 1, prev]),
            )
            length = _norm(trial)
            r = radius[i, j]
            if wp.abs(length - r) <= tol[i]:
                switch = 1
            dr = wp.float64(0.0)
            if k < p:
                z += wp.vec2d(
                    dx[row, j, 1, k] - dx[row, prev, 1, k],
                    dx[row, j, 2, k] - dx[row, prev, 2, k],
                )
                dr = mu * dx[row, j, 0, k]
            if length > r:
                u = trial / length
                z = (r / length) * (z - u * wp.dot(u, z)) + dr * u
        dt[i, j, 0, k] = z[0]
        dt[i, j, 1, k] = z[1]
        prev = j
    if k == 0:
        bad[i] = switch


def _real(x):
    x = np.asarray(x)
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Expected finite real histories")
    return np.ascontiguousarray(x, dtype=np.float64)


def _inputs(elastic, limit):
    e, r = _real(elastic), _real(limit)
    if r.ndim != 2 or not r.size or e.shape != (len(r), 2, r.shape[1]) or (r < 0).any():
        raise ValueError("Expected (points,2,samples) and nonnegative (points,samples) radii")
    return e, r


class WarpReturn:
    """One cycle per point, one tangent sweep per point and derivative column.

    Inputs and outputs are host arrays. CPU handles the outer closure search and
    the 2×2 periodic derivative system. Use only for the sampled return method.
    """

    def __init__(self, device):
        self.device = wp.get_device(device)

    def cycle(self, elastic, limit, offset):
        """Return sampled shear, final offset and per-point slip flags."""
        e, r = _inputs(elastic, limit)
        c = _real(offset)
        if c.shape != (len(r), 2):
            raise ValueError("Expected one offset pair per point")
        with wp.ScopedDevice(self.device):
            shear = wp.empty(e.shape, dtype=wp.float64)
            end = wp.empty(len(r), dtype=wp.vec2d)
            slip = wp.empty(len(r), dtype=wp.int32)
            wp.launch(
                _cycle,
                len(r),
                inputs=[wp.array(e), wp.array(r), wp.array(c, dtype=wp.vec2d)],
                outputs=[shear, end, slip],
            )
            return shear.numpy(), end.numpy(), slip.numpy().astype(bool)

    def sweep(self, elastic, radius, shear, dx, mu, tol, periodic):
        """Return dT and ambiguous-point flags with the same convention as jenkins_tangent."""
        e, r = _inputs(elastic, radius)
        t, dx, tol = map(_real, (shear, dx, tol))
        n, m = r.shape
        if (
            t.shape != e.shape
            or dx.ndim != 4
            or dx.shape[0] not in (1, n)
            or dx.shape[1:3] != (m, 3)
            or not dx.shape[3]
            or tol.shape != (n,)
            or (tol < 0).any()
            or not np.isfinite(mu)
            or mu < 0
        ):
            raise ValueError("Invalid shear, path derivative, friction or switch tolerance")
        p = dx.shape[3]
        columns = p + (2 if periodic else 0)
        with wp.ScopedDevice(self.device):
            dt = wp.empty((n, m, 2, columns), dtype=wp.float64)
            flags = wp.empty(n, dtype=wp.int32)
            wp.launch(
                _sweep,
                (n, columns),
                inputs=[
                    wp.array(e),
                    wp.array(r),
                    wp.array(t),
                    wp.array(dx),
                    float(mu),
                    wp.array(tol),
                    int(periodic),
                ],
                outputs=[dt, flags],
            )
            result, bad = dt.numpy(), flags.numpy().astype(bool)
        if periodic:
            # The initial shear depends on the whole period. Reject near-singular closures.
            system = np.eye(2) - result[:, -1, :, p:]
            bad |= np.linalg.svd(system, compute_uv=False)[:, -1] < 1e-8
            system[bad] = np.eye(2)
            initial = np.linalg.solve(system, result[:, -1, :, :p])
            result[..., :p] += result[..., p:] @ initial[:, None]
        return result[..., :p], bad
