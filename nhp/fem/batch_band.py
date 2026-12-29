"""批量窄带凝聚 / Independent pencils on one frequency grid, using NumPy or CuPy."""

from numbers import Integral

import numpy as np

from nhp.fem.band import BandResult


def grid_peaks(hz, amplitudes):
    """Estimate each channel's strongest sampled peak on a uniform frequency grid.

    Input amplitudes are nonnegative [sample, frequency, channel]. Fit power
    at five grid points around competitive local maxima. Compare
    accepted strictly concave fits with the strongest original sample.
    Hidden peaks between samples still require a finer grid. The estimate
    does not solve the equilibrium at the interpolated frequency.
    """
    if hasattr(amplitudes, "__cuda_array_interface__"):
        import cupy as xp
    else:
        xp = np
    grid, y = xp.asarray(hz), xp.asarray(amplitudes)
    if (
        grid.ndim != 1
        or len(grid) < 5
        or y.ndim != 3
        or y.shape[1] != len(grid)
        or y.dtype.kind not in "fiu"
        or grid.dtype.kind not in "fiu"
    ):
        raise ValueError(
            "Need real amplitudes [sample, frequency, channel] on at least five points"
        )
    grid, y = grid.astype(float, copy=False), y.astype(float, copy=False)
    h = grid[1] - grid[0]
    if not bool(
        (h > 0)
        & xp.isfinite(h)
        & xp.allclose(xp.diff(grid), h, rtol=1e-9, atol=0)
        & xp.isfinite(y).all()
        & (y >= 0).all()
    ):
        raise ValueError("Expected a uniform ascending grid and finite nonnegative amplitudes")
    sampled = y.argmax(axis=1)
    rows = xp.arange(len(y))[:, None]
    cols = xp.arange(y.shape[2])
    top = y[rows, sampled, cols]

    # A lower sample can belong to the highest continuous peak. Refine
    # every competitive interior crest, taking the first point of a plateau.
    mid = y[:, 2:-2]
    # The positive interpolation weights bound the fitted power by
    # 75/64 times the local power plus 3/128 times the channel maximum.
    # Below 90% of the peak amplitude this cannot beat a grid sample.
    cutoff = xp.where(top >= np.finfo(float).tiny, 0.9 * top, 0)
    batch, i, channel = xp.nonzero(
        (mid > y[:, 1:-3]) & (mid >= y[:, 3:-1]) & (mid >= cutoff[:, None, :])
    )
    if not i.size:
        return grid[sampled], top
    i += 2
    # A common scale per channel bounds all five values even when the
    # second neighbour belongs to a much stronger peak.
    scale = top[batch, channel]
    left, a, u, b, right = ((y[batch, i + k, channel] / scale) ** 2 for k in range(-2, 3))
    # P(t)=u+c1*t+...+c4*t^4, t=(f-f_i)/h.
    c1 = (8 * (b - a) - right + left) / 12
    c2 = (16 * (a + b) - left - right - 30 * u) / 24
    c3 = (right - left - 2 * (b - a)) / 12
    c4 = (left + right - 4 * (a + b) + 6 * u) / 24
    ok = 2 * c2 + 6 * abs(c3) + 12 * abs(c4) < 0
    t = xp.zeros_like(u)
    for _ in range(4):
        slope = c1 + t * (2 * c2 + t * (3 * c3 + 4 * t * c4))
        curvature = 2 * c2 + t * (6 * c3 + 12 * t * c4)
        t -= xp.where(ok, slope, 0) / xp.where(ok, curvature, 1)
        ok &= abs(t) < 1
        t = xp.where(ok, t, 0)
    gain = t * (c1 + t * (c2 + t * (c3 + t * c4)))
    slope = c1 + t * (2 * c2 + t * (3 * c3 + 4 * t * c4))
    ok &= (gain > 0) & (abs(slope) <= 1e-9 * abs(c2))
    # Every normalized candidate is nonnegative. Binary64 bit order then
    # matches numeric order. Integer atomics avoid float32 rounding in
    # some CuPy maximum.at implementations.
    ids = batch, channel
    value = xp.where(ok, u + gain, 0)
    power = xp.ones_like(top)
    xp.maximum.at(power.view(xp.uint64), ids, value.view(xp.uint64))
    # nonzero emits crests in increasing frequency order per channel.
    # Keep the first winner on ties. An unmatched slot uses the sample.
    winner = xp.full(top.shape, i.size, dtype=xp.uint64)
    pos = xp.arange(i.size, dtype=xp.uint64)
    xp.minimum.at(winner, ids, xp.where(value == power[ids], pos, i.size))
    first = xp.minimum(winner, i.size - 1)
    refined = grid[i[first]] + h * t[first]
    return xp.where(power > 1, refined, grid[sampled]), top * xp.sqrt(power)


def batch_band(dynamic, drive, output, keep, hz, *, degree=6, mixed=False, tol=1e-8, recover=False):
    """Solve (D - ω²I)x = f. The first keep coordinates are resonant.

    D has shape [sample, dof, dof]. The load, output rows and frequencies
    are shared. Results stay on D's device. The returned residual is a
    truncation and moment error estimate. It does not bound rounding in
    the Schur complement. With recover=True also check the original D.
    """
    if hasattr(dynamic, "__cuda_array_interface__"):
        import cupy as xp
    else:
        xp = np
    d, f, c = (xp.asarray(x, dtype=xp.complex128) for x in (dynamic, drive, output))
    if (
        d.ndim != 3
        or not len(d)
        or d.shape[1] != d.shape[2]
        or f.shape != (d.shape[-1],)
        or c.ndim != 2
        or not len(c)
        or c.shape[1] != len(f)
        or not isinstance(keep, Integral)
        or isinstance(keep, bool)
        or not 0 < keep < len(f)
    ):
        raise ValueError("Expected square pencils with shared drive, outputs and retained size")
    h = xp.asarray(hz)
    if (
        h.ndim != 1
        or h.size < 2
        or h.dtype.kind not in "iuf"
        or not isinstance(degree, Integral)
        or isinstance(degree, bool)
        or degree < 0
        or not 0 < tol < 1
    ):
        raise ValueError(
            "Require a nonconstant frequency grid, integer degree and tolerance in (0,1)"
        )
    norm = xp.linalg.norm(f)
    shift = (2 * np.pi * h.astype(float)) ** 2
    center, radius = (shift.max() + shift.min()) / 2, (shift.max() - shift.min()) / 2
    valid = (norm > 0) & xp.isfinite(norm) & (radius > 0) & xp.isfinite(center)
    valid &= (h.min() >= 0) & xp.isfinite(d).all() & xp.isfinite(c).all()
    if not bool(valid):
        raise ValueError("Check finite inputs, nonnegative frequency span and nonzero drive")
    t = (shift - center) / radius
    m, batch = keep, len(d)
    high = d[:, m:, m:].copy()
    diag = xp.arange(len(f) - m)
    high[:, diag, diag] -= center
    # Small dense high blocks only. Reuse the inverse for all moment columns.
    try:
        inverse = xp.linalg.inv(high.astype(xp.complex64) if mixed else high).astype(
            xp.complex128, copy=False
        )
    except np.linalg.LinAlgError as exc:
        raise ArithmeticError("Singular high block at the chosen precision") from exc
    rhs = xp.concatenate(
        (xp.broadcast_to(f[m:, None], (batch, len(f) - m, 1)), -d[:, m:, :m]), axis=2
    )
    proj = xp.concatenate(
        (-d[:, :m, m:], xp.broadcast_to(c[:, m:], (batch, len(c), len(f) - m))), axis=1
    )
    blocks, errors, moments = [], [], []
    for _ in range(degree + 1):
        x = inverse @ rhs
        if mixed:
            x += inverse @ (rhs - high @ x)
        # E_j = H X_j - r X_{j-1}. Keep column norms for an inexpensive bound.
        errors.append(xp.linalg.norm(high @ x - rhs, axis=1))
        blocks.append(proj @ x)
        if recover:
            moments.append(x)
        rhs = radius * x
    blocks[0][:, :m, 0] += f[:m]
    blocks[0][:, :m, 1:] -= d[:, :m, :m]
    blocks[0][:, m:, 1:] += c[:, :m]
    poly = xp.stack(blocks, axis=1).reshape(batch, degree + 1, -1)
    powers = t[:, None] ** xp.arange(degree + 1)
    coeff = (powers.astype(xp.complex128) @ poly).reshape(batch, len(h), m + len(c), m + 1)
    lhs = -coeff[:, :, :m, 1:]
    diag = xp.arange(m)
    lhs[:, :, diag, diag] -= shift[:, None]
    rhs_low = coeff[:, :, :m, :1]
    try:
        u = xp.linalg.solve(lhs, rhs_low)
    except np.linalg.LinAlgError as exc:
        raise ArithmeticError("Singular retained block") from exc
    w = xp.concatenate((xp.ones_like(u[:, :, :1]), u), axis=2)
    y = (coeff[:, :, m:, :] @ w)[..., 0]
    # 残差分解 / Low balance, high moment errors, then the omitted term.
    low = xp.linalg.norm((lhs @ u - rhs_low)[..., 0], axis=-1)
    upper = (abs(powers) @ xp.stack(errors, axis=1)) * abs(w[..., 0])
    tail = w[..., 0] @ x.transpose(0, 2, 1)
    truncation = xp.linalg.norm(tail, axis=-1) * radius * abs(t) ** (degree + 1)
    residual = xp.hypot(low, upper.sum(axis=-1) + truncation) / norm
    state = None
    if recover:
        for value in reversed(moments[:-1]):
            tail *= t[:, None]
            tail += w[..., 0] @ value.transpose(0, 2, 1)
        state = xp.concatenate((u[..., 0], tail), axis=2)
        # A small Schur residual can hide cancellation in a poorly scaled pencil.
        balance = state @ d.transpose(0, 2, 1) - state * shift[:, None] - f
        residual = xp.maximum(residual, xp.linalg.norm(balance, axis=2) / norm)
    if not bool(xp.isfinite(y).all() & (residual <= tol).all()):
        raise ArithmeticError(
            "Unresolved band. Use double precision, narrow the band or retain more modes."
        )
    return BandResult(y, residual, state)
