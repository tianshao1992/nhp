"""三维弹性摩擦接触 / Periodic two-tangent Jenkins law with normal lift-off.

Each point stores force-scaled Fourier coefficients (kn*u_n, kt*u_1, kt*u_2).
The normal coordinate is positive in compression. DC sine slots are omitted.
"""

from dataclasses import dataclass
from math import tau

import numpy as np

from .analytic.fourier import basis, interval_matrix, sampled_basis
from .events import closed_windows


class ClosureError(RuntimeError):
    """The local history must close before a Newton trial can be accepted."""


@dataclass(frozen=True)
class Law:
    kn: float
    kt: float
    preload: float
    mu: float
    samples: int = 64
    method: str = "return"
    rtol: float = 1e-10  # continuous only, samples controls the maximum ODE step
    transfer: bool = False  # optional positive-contact tangent; replay always uses the ODE

    def __post_init__(self):
        values = self.kn, self.kt, self.preload, self.mu
        if not np.isfinite(values).all() or min(self.kn, self.kt) <= 0 or min(values[2:]) < 0:
            raise ValueError("Require positive stiffness, nonnegative preload and friction")
        if not isinstance(self.samples, int) or self.samples < 4:
            raise ValueError("Need at least four phase intervals")
        if self.method not in ("return", "chord", "continuous"):
            raise ValueError("Use return, chord or continuous projection")
        if type(self.transfer) is not bool or (self.transfer and self.method != "continuous"):
            raise ValueError("Enable transfer only for continuous histories")
        if not 1e-13 <= self.rtol <= 1e-4:
            raise ValueError("Use 1e-13 <= rtol <= 1e-4")

    @property
    def cycle(self):
        if self.method == "continuous":
            raise ValueError("Continuous histories require Fourier coefficients")
        if self.method == "chord":
            from .chord import cycle

            return cycle
        return _cycle


def _return_units(elastic, limit, law):
    """Use a local force unit for sampled disks smaller than one newton.

    Projection is homogeneous in elastic force, friction radius and offset.
    Keep the original absolute closure bound for larger disks. A large normal
    preload alone does not set the scale of a nearly frictionless contact.
    """
    unit = np.ones(len(limit))
    if law.method == "return":
        amplitude = np.maximum(np.max(abs(elastic), axis=(1, 2)), limit.max(axis=1))
        small = (amplitude > 0) & (amplitude < 1)
        if small.any():
            unit[small] = amplitude[small]
            elastic = elastic / unit[:, None, None]
            limit = limit / unit[:, None]
    return elastic, limit, unit


def _cycle(elastic, limit, offset):
    """c 是负的滑块偏置乘刚度。Project both tangents onto one disk."""
    force = np.empty_like(elastic)
    slipped = np.zeros(len(limit), dtype=bool)
    cx, cy = offset.T
    for e, radius, out in zip(elastic.transpose(2, 1, 0), limit.T, force.transpose(2, 1, 0)):
        x, y = e[0] + cx, e[1] + cy
        length = np.hypot(x, y)
        slide = length > radius
        scale = np.minimum(1.0, radius / np.maximum(length, 1e-100))
        out[0], out[1] = x * scale, y * scale
        cx, cy = out[0] - e[0], out[1] - e[1]
        slipped |= slide & (radius > 0) & (length - radius > 1e-9)
    return force, np.column_stack([cx, cy]), slipped


def _closest_offset(centers, radii, first, target):
    """Project the trial mean onto an intersection of disks. None means slip is unavoidable.

    每次加入违反最大的圆盘。若交集仍非空，新的最优点在新增圆周上，
    是该圆周上离原点最近的点，或与某个已有圆周的交点。
    """
    active = []
    i = first
    for _ in radii:
        a, r = centers[i], radii[i]
        direction = target - a
        direction = direction / max(np.hypot(*direction), 1e-100)
        closest = a + r * direction
        if active:
            delta = centers[active] - a
            dist = np.linalg.norm(delta, axis=1)
            other = radii[active]
            if np.any(dist > r + other + 1e-11):
                return None
            valid = (dist >= abs(r - other)) & (dist > 0)
            unit = delta[valid] / dist[valid, None]
            along = (dist[valid] ** 2 + r**2 - other[valid] ** 2) / (2 * dist[valid])
            middle = a + along[:, None] * unit
            side = np.sqrt(np.maximum(0, r * r - along**2))[:, None] * unit[:, ::-1] * [-1, 1]
            candidates = np.vstack([closest, middle + side, middle - side])
            gap = np.linalg.norm(candidates[:, None] - centers[active], axis=2) - other
            feasible = candidates[(gap <= 1e-11).all(axis=1)]
            if not len(feasible):
                return None
            # All candidates lie on the added circle. Comparing their full
            # distances to a distant target would lose every significant bit.
            closest = feasible[np.argmax((feasible - a) @ direction)]
        active.append(i)
        gap = np.linalg.norm(closest - centers, axis=1) - radii
        i = int(np.argmax(gap))
        if gap[i] <= 1e-11:
            return closest
    return None


def _disk_history(trial, grid, dc, law, full):
    """Sample only AC shear. The trial DC is a projection target, not a motion."""
    history = trial @ grid.T
    radius = law.mu * np.maximum(history[:, 0], 0)
    elastic, limit, unit = _return_units(history[:, 1:], radius, law)
    with np.errstate(over="ignore"):
        target = np.where(full[:, None], dc, 0.0) / unit[:, None]
        x, y = (elastic + target[:, :, None]).transpose(1, 0, 2)
        distance = np.hypot(x, y)
    if not np.isfinite(distance).all():
        raise ClosureError("Unrepresentable trial shear in local force units")
    return elastic, limit, unit, target, distance


def _stick(elastic, limit, target, distance):
    """Project the trial DC onto feasible reaction means to minimize plastic offset."""
    centers = -elastic.transpose(0, 2, 1)
    idx = np.arange(len(limit))
    first = (distance - limit).argmax(axis=1)
    a = centers[idx, first]
    radius = limit[idx, first]
    mean = a + radius[:, None] * ((target - a) / distance[idx, first, None])
    stuck = (np.linalg.norm(mean[:, None] - centers, axis=2) <= limit + 1e-11).all(axis=1)
    # A pair of disjoint disks proves nonexistence without testing all intersections.
    conflict = (np.linalg.norm(a[:, None] - centers, axis=2) > limit + radius[:, None]).any(axis=1)
    for j in np.flatnonzero(~(stuck | conflict)):
        solution = _closest_offset(centers[j], limit[j], first[j], target[j])
        if solution is not None:
            stuck[j], mean[j] = True, solution
    return stuck, mean


def _pair_seed(elastic, limit):
    """精确双圆盘初值 / Try a two-slip cycle, retaining zero if it is not certified.

    cⱼ = projection of cⱼ₋₁ onto the disk centered at −Eⱼ with radius Rⱼ.
    Two disjoint disks can shuttle the offset between their closest points
    only if every intermediate disk contains the corresponding offset.
    """
    n, m = limit.shape
    seed = np.zeros((n, 2))
    rows = np.arange(n)
    # 切向直流仅平移所有圆盘。Use a translation-invariant O(m) search for one pair.
    center = elastic.mean(axis=2, keepdims=True)
    i = (np.linalg.norm(elastic - center, axis=1) - limit).argmax(axis=1)
    delta = elastic - elastic[rows, :, i][:, :, None]
    distance = np.linalg.norm(delta, axis=1)
    j = (distance - limit).argmax(axis=1)
    length = distance[rows, j]
    rounding = 32 * np.finfo(float).eps * np.max(abs(elastic), axis=(1, 2))
    idx = np.flatnonzero(length > limit[rows, i] + limit[rows, j] + rounding)
    if not len(idx):
        return seed

    # a < b. cₐ is carried through [a,b), c_b crosses the periodic cut.
    a, b = np.minimum(i[idx], j[idx]), np.maximum(i[idx], j[idx])
    u = (elastic[idx, :, b] - elastic[idx, :, a]) / length[idx, None]
    ca = -elastic[idx, :, a] - limit[idx, a, None] * u
    cb = -elastic[idx, :, b] + limit[idx, b, None] * u
    phase = np.arange(m)
    first = (a[:, None] <= phase) & (phase < b[:, None])
    offset = np.where(first[:, None], ca[:, :, None], cb[:, :, None])
    excess = np.linalg.norm(elastic[idx] + offset, axis=1) - limit[idx]
    valid = excess.max(axis=1) <= rounding[idx]
    seed[idx[valid]] = cb[valid]
    return seed


def _periodic(elastic, limit, cycle, *, backend=None):
    """求 c(2π)=c(0)。Accelerate weak contraction using the two offset directions."""
    # 始终重放整圈。Only the sampled return map is a sequence of disk projections.
    offset = _pair_seed(elastic, limit) if cycle is _cycle else np.zeros((len(limit), 2))
    if backend is not None:
        if cycle is not _cycle:
            raise ValueError("Only the sampled return map can use a custom sweep")
        cycle = backend.cycle
    for k in range(50):
        force, end, slipped = cycle(elastic, limit, offset)
        gap = end - offset
        defect = np.max(np.abs(gap), axis=1)
        if np.max(defect) < 1e-10:
            return force, defect, slipped
        if k == 0:
            offset = end
            continue
        # For active slip a tiny change in initial shear can persist for many periods.
        active = defect >= 1e-10
        e, r = elastic[active], limit[active]
        step = 1e-6
        perturbed = offset[active, None] + step * np.eye(2)
        _, shifted, _ = cycle(e.repeat(2, axis=0), r.repeat(2, axis=0), perturbed.reshape(-1, 2))
        j = (shifted.reshape(-1, 2, 2) - end[active, None]).transpose(0, 2, 1) / step
        delta = np.linalg.pinv(np.eye(2) - j, rcond=1e-7) @ gap[active, :, None]
        trial = offset[active] + delta[:, :, 0]
        _, after, _ = cycle(e, r, trial)
        accept = np.max(abs(after - trial), axis=1) < 0.9 * defect[active]
        offset[active] = np.where(accept[:, None], trial, end[active])
    raise ClosureError(f"Friction history did not close: {max(defect):.3g}")


def _open_arc(q, windows, law, keep):
    """Recontact starts with T = 0. Integrate normal force exactly on each closed arc."""
    nh = (q.shape[1] + 1) // 2
    force = np.zeros_like(q)
    slipped = False
    for left, right in windows:
        moment = interval_matrix(nh, left, right)[np.ix_(keep, keep)]
        force[0] += moment @ q[0]
        phase = np.linspace(left, right, law.samples + 1)
        grid = basis(phase, nh)[:, keep]
        normal, t1, t2 = grid @ q[0], grid @ q[1], grid @ q[2]
        # Exactly zero at opening and recontact, even when the two events lie in one grid cell.
        normal[[0, -1]] = 0
        elastic = np.array([[t1, t2]])
        e, r, unit = _return_units(elastic, law.mu * np.maximum(normal[None], 0), law)
        shear, _, slip = law.cycle(e, r, -e[:, :, 0])
        shear *= unit[:, None, None]
        slipped |= slip[0]
        # Integrate E(θ)-E(left) exactly and only sample the slider correction.
        stick = q[1:].copy()
        stick[:, 0] -= elastic[0, :, 0]
        force[1:] += stick @ moment.T
        correction = shear[0] - stick @ grid.T
        correction[:, [0, -1]] *= 0.5
        weight = (right - left) / (tau * law.samples)
        force[1:] += (correction @ grid) * weight * np.r_[1, np.full(len(keep) - 1, 2)]
    return force, slipped


def _first_harmonic(trial, law):
    """H=1 只有一个闭合区间。Batch the moving endpoints and analytic normal moments."""
    mean, cosine, sine = trial[:, 0].T
    amplitude = np.hypot(cosine, sine)
    center = np.arctan2(sine, cosine)
    half = np.arccos(np.clip(-mean / amplitude, -1, 1))
    phase = center[:, None] + half[:, None] * np.linspace(-1, 1, law.samples + 1)
    grid = np.stack((np.ones_like(phase), np.cos(phase), np.sin(phase)), axis=1)
    path = trial @ grid
    elastic = path[:, 1:]
    limit = law.mu * np.maximum(path[:, 0], 0)
    limit[:, [0, -1]] = 0
    e, r, unit = _return_units(elastic, limit, law)
    shear, _, slipped = law.cycle(e, r, -e[:, :, 0])
    stick_error = abs(shear - (e - e[:, :, :1])).max(axis=(1, 2))
    shear *= unit[:, None, None]
    force = np.empty_like(trial)
    weight = (half / (np.pi * law.samples))[:, None, None] * np.array([1, 2, 2])
    force[:, 1:] = (shear @ grid.transpose(0, 2, 1)) * weight
    for i in np.flatnonzero((~slipped) & (stick_error < 1e-11)):
        mat = interval_matrix(2, center[i] - half[i], center[i] + half[i])
        stick = trial[i, 1:].copy()
        stick[:, 0] -= elastic[i, :, 0]
        force[i, 1:] = stick @ mat[np.ix_([0, 2, 3], [0, 2, 3])].T
    # N(θ) = mean + amplitude*cos(θ-center) for |θ-center| < half.
    force[:, 0, 0] = (mean * half + amplitude * np.sin(half)) / np.pi
    factor = (half - np.sin(half) * np.cos(half)) / np.pi
    force[:, 0, 1:] = trial[:, 0, 1:] * factor[:, None]
    return force, 1 - half / np.pi, slipped


def _coefficients(q, law):
    if np.iscomplexobj(q):
        raise ValueError("Use real Fourier coefficients")
    q = np.asarray(q, dtype=float)
    if q.ndim != 3 or not np.isfinite(q).all():
        raise ValueError("Expected finite Fourier coefficients in three dimensions")
    width = q.shape[2]
    if q.shape[1] != 3 or width % 2 != 1 or (law.method != "continuous" and law.samples < width):
        raise ValueError("Expected (points, 3, 1+2H) and at least 1+2H samples")
    return q


def stick_violation(q, law):
    """全粘反证 / Lower bound (N) on the extra friction radius needed for constant offset.

    Use the same force-scaled q as project. Full stick needs |E(θ)+c| ≤ R(θ)
    with one constant c and R = μ max(P+q_n, 0). Thus any two phases must
    satisfy |E₁−E₂| ≤ R₁+R₂. A positive result rules out full-cycle stick.
    零值不能证明全粘。分离时切向偏置会重置，不能据此判定接触弧内滑移。
    """
    q = _coefficients(q, law)
    n, _, width = q.shape
    h = width // 2
    if h == 0 or n == 0:
        return np.zeros(n)

    # 切向常量先消去 / Ignore tangential DC to avoid subtracting large offsets.
    normal = law.preload + q[:, 0, :1]

    def excess(left, right):
        radius = np.maximum(normal + left[:, 0], 0) + np.maximum(normal + right[:, 0], 0)
        distance = np.linalg.norm(left[:, 1:] - right[:, 1:], axis=1)
        return 0.5 * (distance - law.mu * radius).max(axis=1)

    # 主谐波椭圆长轴。Test both ends using the complete trajectory.
    modes = q[:, 1:, 1:].reshape(n, 2, h, 2).transpose(0, 2, 1, 3)
    dominant = np.linalg.norm(modes, axis=(2, 3)).argmax(axis=1)
    _, _, vt = np.linalg.svd(modes[np.arange(n), dominant])
    angle = np.arctan2(vt[:, 0, 1], vt[:, 0, 0])
    phases = (angle[:, None] + [0, np.pi]) / (dominant[:, None] + 1)
    ends = q[..., 1:] @ basis(phases, h + 1)[..., 2:].swapaxes(1, 2)
    bound = excess(ends[..., :1], ends[..., 1:])

    # π, π/2, ... also test even harmonics, which cancel in half-cycle differences.
    count = 16 * 2 ** (h - 1).bit_length()
    spectrum = np.zeros((n, 3, h + 1), complex)
    spectrum[..., 1:] = 0.5 * (q[..., 1::2] - 1j * q[..., 2::2])
    values = np.fft.irfft(spectrum, n=count, norm="forward")
    for j in range(1, h.bit_length() + 1):
        other = np.roll(values, count // 2**j, axis=2)
        bound = np.maximum(bound, excess(values, other))

    # 擦边留出舍入余量 / Suppress roundoff at grazing.
    scale = law.mu * (law.preload + abs(q[:, 0]).sum(axis=1)) + abs(q[:, 1:, 1:]).sum(axis=(1, 2))
    return np.maximum(0, bound - 16 * width * np.finfo(float).eps * scale)


def project(q, law):
    """Return incremental force, open fraction, sliding flag and history mismatch per point."""
    if law.method == "continuous":
        from .jenkins_open import reference

        return reference(q, law, rtol=law.rtol, panels=law.samples)
    q = _coefficients(q, law)
    n, _, width = q.shape
    nh = (width + 1) // 2
    keep = np.r_[0, 2 : width + 1]
    grid, transform = sampled_basis(nh, law.samples)
    trial = q.copy()
    trial[:, 0, 0] += law.preload
    # A reset erases the constant bias. Keep it separately for possible stick.
    trial[:, 1:, 0] = 0
    # A closed normal force increment is q itself. Reconstructing it by
    # subtracting a large static preload can erase a real Newton residual.
    force = q.copy()
    opened, slipped, defect = np.zeros(n), np.zeros(n, bool), np.zeros(n)
    # Sum of harmonic moduli is an upper bound. Resolve every ambiguous normal event.
    amplitudes = np.hypot(trial[:, 0, 1::2], trial[:, 0, 2::2])
    possible = trial[:, 0, 0] <= amplitudes.sum(axis=1)
    if nh == 2:
        amplitude = np.hypot(trial[:, 0, 1], trial[:, 0, 2])
        detached = trial[:, 0, 0] <= -amplitude
        force[detached], opened[detached] = 0, 1
        moving = np.abs(trial[:, 0, 0]) < amplitude
        if np.any(moving):
            force[moving], opened[moving], slipped[moving] = _first_harmonic(trial[moving], law)
        possible[:] = False
    for i in np.flatnonzero(possible):
        coeff = np.zeros(2 * nh)
        coeff[keep] = trial[i, 0]
        windows, whole = closed_windows(coeff.reshape(nh, 2))
        if not whole:
            opened[i] = 1 - sum(right - left for left, right in windows) / tau
            force[i], slipped[i] = _open_arc(trial[i], windows, law, keep)

    # Only open windows above integrated absolute normal forces.
    force[opened != 0, 0, 0] -= law.preload
    if law.mu == 0:
        force[:, 1:] = 0
        return force, opened, np.zeros(n, bool), defect

    full = opened == 0
    if not np.any(full):
        return force, opened, slipped, defect
    e, r, unit, target, distance = _disk_history(trial, grid[:, keep], q[:, 1:, 0], law, full)
    active = full & (distance > r).any(axis=1)
    if np.any(active):
        points = np.flatnonzero(active)
        stuck, mean = _stick(e[points], r[points], target[points], distance[points])
        force[points[stuck], 1:, 0] = mean[stuck] * unit[points[stuck], None]
        moving = points[~stuck]
        if len(moving):
            shear, gap, slipped[moving] = _periodic(e[moving], r[moving], law.cycle)
            defect[moving] = gap * unit[moving]
            force[moving, 1:] = (shear @ transform[keep].T) * unit[moving, None, None]
    return force, opened, slipped, defect
