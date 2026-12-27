"""事件摩擦的周期量 / Peaks, work and unresolved force for a given HB orbit."""

from dataclasses import dataclass
from math import ceil, pi, tau

import numpy as np
from scipy.fft import irfft, next_fast_len
from scipy.special import roots_legendre

from ..forces import Friction
from ..forces.analytic.fourier import basis
from ..forces.analytic.friction import prepare
from ..forces.events import find_crossings


@dataclass(frozen=True)
class ContactCycle:
    normal_peak: float
    shear_peak: float
    open_fraction: float
    sliding_fraction: float
    loss: float
    normal_work: float
    normal_tail_rms: float
    shear_tail_rms: float
    normal_margin: float = np.inf


def harmonic_work(displacement, force):
    """Signed work per harmonic and coordinate over one fundamental period.

    Coefficients use a − i b with shape (H+1,) or (H+1, n). The DC row is real.
    W[h,j] = πh Im(conj(d[h,j]) F[h,j]). 单阶可为负，求和后才是周期净功。
    """
    d, f = np.asarray(displacement), np.asarray(force)
    if (
        d.ndim not in (1, 2)
        or not d.size
        or d.shape != f.shape
        or any(
            z.dtype.kind not in "fiuc" or not np.isfinite(z).all() or z[0].imag.any()
            for z in (d, f)
        )
    ):
        raise ValueError("Expected matching finite Fourier coefficients with real DC")
    h = np.arange(len(d)) if d.ndim == 1 else np.arange(len(d))[:, None]
    return pi * h * (d.astype(complex, copy=False).conj() * f).imag


def _turns(pairs):
    # d(a cos hθ + b sin hθ)/dθ = h(b cos hθ − a sin hθ).
    h = np.arange(len(pairs))
    slope = np.column_stack((h * pairs[:, 1], -h * pairs[:, 0]))
    phases, crossing, _ = find_crossings(slope, slip_rate=True)
    roots = phases[crossing]
    return np.r_[roots, roots + tau]


def _values(phase, coefficients):
    """Evaluate a real series off grid without a large phase-by-harmonic array.

    取最近 FFT 节点 θ₀，在 θ₀ 展开至 14 阶。对每个谐波 |k(θ−θ₀)| ≤ π/8。
    The Taylor remainder per unit coefficient is below (π/8)^15 / 15!.
    """
    nh = len(coefficients) // 2
    if nh == 1 or nh * len(phase) <= 65536:
        return basis(phase, nh) @ coefficients
    h = nh - 1
    n = next_fast_len(8 * nh, real=True)
    grid = phase * (n / tau)
    nearest = np.rint(grid).astype(int)
    offset = (grid - nearest) * (tau * h / n)
    index = nearest % n
    spectrum = 0.5 * (coefficients[::2] - 1j * coefficients[1::2])
    spectrum[0] = coefficients[0]
    # 分开缩放幂和导数，避免直接形成 k^14。DC is not doubled in irfft.
    rate = 1j * np.arange(nh) / h
    power = np.ones_like(offset)
    values = irfft(spectrum, n, norm="forward")[index]
    for j in range(1, 15):
        spectrum *= rate
        power *= offset / j
        values += irfft(spectrum, n, norm="forward")[index] * power
    return values


_NODES, _WEIGHTS = roots_legendre(24)


def _error_energy(delta, moment, left, right):
    # 区间矩已含 Fourier 权重，非零阶乘 1/2 即为周期均方贡献。
    product = moment @ delta
    mean_square = delta[0] * product[0] + 0.5 * (delta[2:] @ product[2:])
    width = right - left
    if mean_square >= 1e-7 * (width / tau) * np.sum(abs(delta)) ** 2:
        return mean_square
    # Thin grazing windows can cancel large terms in the quadratic form.
    # 在同一事件区间内直接积误差平方，保留微小的正值。
    nh = len(delta) // 2
    if nh * width < 32:
        z, w = roots_legendre(max(16, int(2 * nh * width) + 4))
        phase = left + 0.5 * width * (z + 1)
        error = _values(phase, delta)
        return width / (2 * tau) * (w @ (error**2))
    # 误差平方最高频率 2H，令每半段的最大相位增量 ≤ 8。
    # One 24-point rule per subinterval integrates polynomials through degree 47.
    count = ceil(nh * width / 8)
    step = width / count
    phase = left + step * (np.arange(count)[:, None] + 0.5 * (_NODES + 1))
    error = _values(phase.ravel(), delta).reshape(phase.shape)
    return step / (2 * tau) * ((error**2).sum(axis=0) @ _WEIGHTS)


def contact_cycle(law, displacement):
    """Inspect one coupled event Jenkins contact. Input is local (H+1, 2) in a−ib.

    Return total normal and absolute shear peaks, fractions of the full period,
    signed tangential and normal work, and force RMS above H. The latter measures
    the force projection for this orbit, not the error of the displacement itself.
    normal_margin is the smallest |N*| at a stationary point of the trial
    normal force, including extrema inside gaps. It is in force units.
    法向峰值含预载。开离段的驻点也要使用未截断的试算法向力。
    """
    return _inspect(law, displacement)[0]


def _inspect(law, displacement, *, matrix_free=False):
    """Compute cycle metrics and the switching schedule from one projection."""
    if not isinstance(law, Friction) or law.a0 is not None or law.integration != "event":
        raise ValueError("Expected a coupled two-axis event friction law")
    d = np.asarray(displacement)
    if (
        d.ndim != 2
        or d.shape[1] != 2
        or not len(d)
        or d.dtype.kind not in "fiuc"
        or not np.isfinite(d).all()
        or d[0].imag.any()
    ):
        raise ValueError("Expected finite (H+1, 2) local coefficients with real DC")
    d = d.astype(complex, copy=False)
    pairs = np.stack((d.real, -d.imag), axis=1)
    cycle = prepare(law, pairs, samples=None, matrix_free=matrix_free)
    traction = cycle.force.copy()
    traction[0, 0, 1] += max(cycle.parameter_values[2], 0.0)
    work = harmonic_work(d, traction[:, 0] - 1j * traction[:, 1]).sum(axis=0)

    # Slip traction follows ±μN. Only the two displacement series need stationary phases.
    stationary = [_turns(pairs[:, :, axis]) for axis in range(2)]
    # A nearby touch can be invisible in every current event and in max(N, 0).
    # 驻点已覆盖两周期，只算第一周期。常值时任取相位零。
    phases = stationary[1][stationary[1] < tau]
    trial = cycle.laws["normal"].coefficients
    margin = np.min(abs(_values(phases, trial))) if phases.size else abs(trial[0])
    peak = np.zeros(2)
    tail2 = np.zeros(2)
    opened = sliding = 0.0
    events = []
    for axis in range(2):
        retained = traction[:, :, axis].ravel()
        for left, right, mode, c, moment in cycle.panels(axis):
            if axis == 0 and (not events or events[-1][0] != mode):
                events.append((mode, left))
            if mode == "open":
                if axis == 1:
                    opened += right - left
            else:
                if mode in ("positive", "negative"):
                    sliding += right - left
                roots = stationary[0 if mode == "elastic" else 1]
                phases = np.r_[left, roots[(roots > left) & (roots < right)], right]
                values = _values(phases, c)
                peak[axis] = max(peak[axis], np.max(abs(values)))

            # Integrate (F − F_H)² directly to avoid subtracting nearly equal energies.
            tail2[axis] += _error_energy(c - retained, moment, left, right)
    tail = np.sqrt(tail2)
    # 零相位只是截面。Remove a spurious cut in a wrap-around interval.
    if len(events) > 1 and events[0][0] == events[-1][0]:
        events.pop(0)
    metrics = ContactCycle(
        normal_peak=float(peak[1]),
        shear_peak=float(peak[0]),
        open_fraction=opened / tau,
        sliding_fraction=sliding / tau,
        loss=float(work[0]),
        normal_work=float(work[1]),
        normal_tail_rms=float(tail[1]),
        shear_tail_rms=float(tail[0]),
        normal_margin=float(margin),
    )
    return metrics, tuple(events)
