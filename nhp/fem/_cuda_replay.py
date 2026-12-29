"""Optional FP64 residual screen for a fixed real CSR pencil on CUDA."""

import numpy as np
from scipy.linalg import norm

# Every rounded product and sum has a separate, exactly recovered tail.
# Use explicit round-to-nearest intrinsics even when contraction is enabled.
_SOURCE = r"""
struct Sum {
    double high, low, magnitude;

    __device__ void add(double v) {
        const double s = __dadd_rn(high, v);
        const double z = __dsub_rn(s, high);
        const double e = __dadd_rn(__dsub_rn(high, __dsub_rn(s, z)), __dsub_rn(v, z));
        low = __dadd_rn(low, e);
        high = s;
        magnitude = __dadd_rn(magnitude, fabs(v));
    }
    __device__ void product(double a, double x) {
        const double p = __dmul_rn(a, x);
        add(p);
        add(__fma_rn(a, x, -p));
    }
    __device__ void triple(double a, double s, double x) {
        const double p = __dmul_rn(s, x);
        product(a, p);
        product(a, __fma_rn(s, x, -p));
    }
};

extern "C" __global__ void replay(
    const long long n, const double* k, const long long* kp, const long long* kj,
    const double* m, const long long* mp, const long long* mj, const double2* b,
    const double2* x, const double sr, const double si, double2* r, double2* magnitudes
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Sum re = {b[i].x, 0., fabs(b[i].x)};
    Sum im = {b[i].y, 0., fabs(b[i].y)};
    for (long long t = kp[i]; t < kp[i+1]; ++t) {
        const double2 v = x[kj[t]];
        re.product(-k[t], v.x);
        im.product(-k[t], v.y);
    }
    for (long long t = mp[i]; t < mp[i+1]; ++t) {
        const double2 v = x[mj[t]];
        re.triple(m[t], sr, v.x);
        re.triple(m[t], -si, v.y);
        im.triple(m[t], sr, v.y);
        im.triple(m[t], si, v.x);
    }
    r[i] = make_double2(__dadd_rn(re.high, re.low), __dadd_rn(im.high, im.low));
    magnitudes[i] = make_double2(re.magnitude, im.magnitude);
}
"""


def _safe(values):
    # The finest possible grid after three multiplications of input factors
    # is 2**-906. Leave headroom for every intermediate and for summation.
    mag = np.abs(values)
    return bool(np.all((mag == 0) | ((mag >= 2.0**-250) & (mag <= 2.0**250))))


def _csr(a, n):
    if a.format != "csr" or a.shape != (n, n) or a.dtype.kind not in "fiu":
        raise ValueError("CUDA replay requires matching real CSR matrices")
    p, j = a.indptr, a.indices
    if (
        p.shape != (n + 1,)
        or j.ndim != 1
        or p.dtype.kind != "i"
        or j.dtype.kind != "i"
        or p[0] != 0
        or p[-1] != len(j)
        or a.data.shape != j.shape
        or np.any(p[1:] < p[:-1])
        or np.any(j < 0)
        or np.any(j >= n)
    ):
        raise ValueError("Invalid CSR storage for CUDA replay")
    return (
        a.data.astype(float, copy=False),
        p.astype(np.int64, copy=False),
        j.astype(np.int64, copy=False),
    )


class _CudaReplay:
    """Cache K, M and b on the active device. A rejected screen returns None."""

    def __init__(self, k, m, b):
        b = np.ascontiguousarray(b, dtype=complex)
        self.n = len(b)
        if b.shape != (self.n,) or not self.n:
            raise ValueError("Expected a nonempty load vector")
        kd, kp, kj = _csr(k, self.n)
        md, mp, mj = _csr(m, self.n)
        width = 1 + 2 * int(np.diff(kp).max()) + 8 * int(np.diff(mp).max())
        self._fixed = None
        if width > 2**20 or not all(_safe(u) for u in (kd, md, b.real, b.imag)):
            return

        import cupy as cp

        self._device = cp.cuda.Device()
        self._kernel = cp.RawKernel(_SOURCE, "replay")
        self._fixed = tuple(cp.asarray(u, order="C") for u in (kd, kp, kj, md, mp, mj, b))
        # Inputs may be temporary casts. Complete setup before another stream uses them.
        cp.cuda.get_current_stream().synchronize()
        self._scale = 8 * np.finfo(float).eps ** 2 * (width + 1) ** 2

    def screen(self, shift, x, target):
        x = np.ascontiguousarray(x, dtype=complex)
        if x.shape != (self.n,):
            raise ValueError("Expected one displacement vector")
        if (
            self._fixed is None
            or target is None
            or not 0 < target < np.inf
            or not _safe([shift.real, shift.imag])
            or not _safe(x.real)
            or not _safe(x.imag)
        ):
            return None

        import cupy as cp

        with self._device:
            r = cp.empty((2, self.n), dtype=complex)
            args = (
                np.int64(self.n),
                *self._fixed,
                cp.asarray(x),
                np.float64(shift.real),
                np.float64(shift.imag),
                r[0],
                r[1],
            )
            self._kernel(((self.n + 127) // 128,), (128,), args)
            residual, magnitude = r.get()
        # TwoSum errors total at most gamma_N times the absolute sum.
        # Accumulating those errors adds another factor gamma_N, N <= 2**20.
        # Allow for the measured magnitude, final rounding and norm comparison.
        size = norm(residual)
        budget = 16 * (self.n + 1) * np.finfo(float).eps
        error = self._scale * norm(magnitude) + budget * max(size, target)
        if error < min(abs(size - target), 1e-3 * size):
            return residual
        return None
