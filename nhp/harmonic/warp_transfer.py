"""Apply complex port transfers to real harmonic pairs without staging a transpose."""

import warp as wp


@wp.kernel(enable_backward=False)
def _pairs(
    re: wp.array3d(dtype=wp.float64),
    im: wp.array3d(dtype=wp.float64),
    x: wp.array(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
    adjoint: int,
    width: int,
):
    # G uses one block per row. For Gᴴ a block handles four adjacent columns
    # so neighbouring lanes still read contiguous entries of the original G.
    h, group, lane = wp.tid()
    column = lane % width
    row = group * width + column
    w = 2 * re.shape[0] - 1
    k = wp.max(2 * h - 1, 0)
    a = wp.float64(0.0)
    b = wp.float64(0.0)
    # A padded column contributes zeros but still reaches every tile operation.
    n = re.shape[1] if row < re.shape[1] else 0
    for j in range(lane // width, n, wp.block_dim() // width):
        u = x[j * w + k]
        i, col = row, j
        if adjoint:
            i, col = j, row
        r = re[h, i, col]
        if h == 0:  # Real DC has no sine partner.
            a += r * u
        else:
            v = x[j * w + k + 1]
            s = im[h, i, col]
            if adjoint:  # (r - i s) (u - i v) for the conjugate transpose.
                s = -s
            a += r * u + s * v
            b += r * v - s * u
    ta, tb = wp.tile(a), wp.tile(b)
    real = wp.float64(0.0)
    sine = wp.float64(0.0)
    if width == 1:
        real = wp.tile_sum(ta)[0]
        sine = wp.tile_sum(tb)[0]
    else:
        # Sum lanes with this output column. One writer per pair, no atomics.
        for t in range(column, wp.block_dim(), width):
            real += ta[t]
            sine += tb[t]
    if lane < width and row < re.shape[1]:
        out[row * w + k] = real
        if h > 0:
            out[row * w + k + 1] = sine


def launch_transfer(g, x, out, adjoint):
    """Apply G or Gᴴ to [DC, a1, b1, ...] on the current device.

    g is the pair (real, imag) of shape (H+1, n, n). x and out must be
    contiguous, disjoint real vectors of length (2H+1)n, with harmonics innermost.
    """
    re, im = g
    nh, n, m = re.shape
    if not nh or not n or n != m or im.shape != re.shape:
        raise ValueError("Expected matching square harmonic blocks")
    if (
        x.shape != (n * (2 * nh - 1),)
        or out.shape != x.shape
        or not x.is_contiguous
        or not out.is_contiguous
        or abs(x.ptr - out.ptr) < x.size * x.strides[0]
    ):
        raise ValueError("Use distinct vectors with one real Fourier expansion per coordinate")
    width = 4 if adjoint and x.device.is_cuda else 1
    rows = nh, (n + width - 1) // width
    wp.launch_tiled(_pairs, dim=rows, inputs=[*g, x, out, int(adjoint), width], block_dim=32)
