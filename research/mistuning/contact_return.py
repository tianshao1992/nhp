"""八叶失谐：保留粘着记忆的局部打靶 / Event shooting in real full-ring modes."""

from dataclasses import dataclass
from math import tau

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare
from papers.disk import ALPHA, BETA
from papers.mistuning import Ring

from .contact import EO4
from .reduction import augment, ritz

KT, KN, MU = 0.10, 0.22, 0.30
SIGN = {"positive": 1, "negative": -1}


class Basis:
    """Mass-normalized mistuned open modes, optionally enriched by static port shapes."""

    def __init__(self, model, count):
        if not isinstance(count, int) or not 0 < count < model.k.shape[0]:
            raise ValueError("Expected a positive modal count below the FE dimension")
        self.model = model
        lu = splu(model.k.tocsc(), permc_spec="MMD_ATA")
        inverse = LinearOperator(model.k.shape, matvec=lu.solve, dtype=float)
        lam, v = eigsh(
            model.k,
            M=model.m,
            k=count,
            sigma=0,
            OPinv=inverse,
            v0=np.random.default_rng(19).normal(size=model.k.shape[0]),
            tol=1e-9,
        )
        self.modes = v[:, np.argsort(lam)]
        self.load = lu.solve(model.input.T.toarray())

    def project(self, count, *, static=True):
        if not 1 <= count <= self.modes.shape[1]:
            raise ValueError("Unavailable number of full-ring modes")
        m = self.model
        v = self.modes[:, :count]
        if static:
            v = augment(v, self.load, m.m)
        lam, v = ritz(v, m.k, m.m)
        return Modes(lam, m.input @ v, m.output @ v)


@dataclass
class Modes:
    values: np.ndarray
    load: np.ndarray
    observe: np.ndarray

    def _flexibility(self, hz, q):
        if (
            q.ndim != 4
            or q.shape[0] != 8
            or q.shape[2:] != (2, 2)
            or q.shape[1] < 2
            or not 0 < hz < np.inf
        ):
            raise ValueError("Expected a positive frequency and (8,H+1,2,2) contact seed")
        h = np.arange(q.shape[1])
        w = (tau * hz * h)[:, None]
        lam = self.values
        return 1e6 / (lam - w * w + 1j * w * (ALPHA + BETA * lam))

    def seed(self, hz, preload, q, *, fixed_stick=False):
        """Re-solve HB on this same modal system before closing the time-domain cycle."""
        g = self._flexibility(hz, q)
        kernel = ((self.observe * g[:, None, :]) @ self.load.T).reshape(len(g), 8, 3, 8, 3)
        hb = Ring(kernel).solve(preload, seed=q)
        return hb, *self.initial(hz, preload, hb.q, fixed_stick=fixed_stick)

    def initial(self, hz, preload, q, *, fixed_stick=False):
        """仅构造打靶初值 / Project an HB shape without assuming it solves this model."""
        g = self._flexibility(hz, q)
        h = np.arange(len(g))
        events, forces = [], []
        offsets = {}
        for j, (p, u) in enumerate(zip(preload, q, strict=True)):
            law = Friction((0, 1), kx=KT, ky=KN, n0=p, mu=MU, integration="event")
            part = prepare(law, u, None, matrix_free=True)
            forces.append(part.force[:, 0] - 1j * part.force[:, 1])
            panels = list(part.panels(0))
            if len(panels) == 1:
                if fixed_stick and panels[0][2] == "elastic":
                    # Keep the selected physical offset, including the tangential DC shift.
                    offsets[j] = float(panels[0][3][0] - KT * u[0, 0, 0])
                    continue
                raise ArithmeticError("Unresolved permanent memory or inactive joint")
            for k, (angle, _, state, c, _) in enumerate(panels):
                if state != panels[k - 1][2]:
                    # The projection omits DC in tangential stick. Restore it in w=T−kt q_t.
                    events.append((angle % tau, j, state, float(c[0] - KT * u[0, 0, 0])))
        phase, times, changes, modes, memory = _section(events, offsets)
        r = np.zeros((len(h), 8, 3), complex)
        r[:, :, :2] = -np.stack(forces, axis=1)
        r[1, :, 2] = EO4
        x = g * (r.reshape(len(h), -1) @ self.load) * np.exp(1j * h[:, None] * phase)
        cycle = Cycle(self, hz, preload, phase, modes, fixed_stick=tuple(offsets))
        initial = np.r_[cycle.freq * x.real.sum(axis=0), -h @ x.imag, memory]
        return cycle, Orbit(initial, times, changes)


def _section(events, offsets=None):
    """Put the section inside the longest interval free of events on any joint."""
    if not events:
        raise ArithmeticError("At least one switching joint is required")
    angles = np.sort([e[0] for e in events])
    widths = np.diff(np.r_[angles, angles[0] + tau])
    i = np.argmax(widths)
    phase = (angles[i] + widths[i] / 2) % tau
    ordered = sorted(((a - phase) % tau, j, m, c) for a, j, m, c in events)
    modes = [""] * 8
    memory = np.zeros(8)
    for j, w in (offsets or {}).items():
        modes[j], memory[j] = "elastic", w
    for _, j, m, c in ordered:
        modes[j] = m
        memory[j] = c if m == "elastic" else 0.0
    if not all(modes):
        raise ArithmeticError("Every joint requires events or a permanent stick offset")
    return (
        phase,
        np.array([e[0] for e in ordered]),
        tuple((j, m) for _, j, m, _ in ordered),
        tuple(modes),
        memory,
    )


@dataclass
class Orbit:
    initial: np.ndarray
    times: np.ndarray
    changes: tuple[tuple[int, str], ...]


@dataclass
class Return:
    orbit: Orbit
    matrix: np.ndarray
    frozen: np.ndarray
    error: float
    reversal: int
    min_margin: float
    open_fraction: np.ndarray
    fixed_stick: tuple[int, ...] = ()

    @property
    def radius(self):
        return float(np.max(abs(np.linalg.eigvals(self.matrix))))

    @property
    def transverse(self):
        """Return restricted to perturbations that preserve each permanent offset."""
        rows = np.ones(len(self.matrix), dtype=bool)
        rows[np.asarray(self.fixed_stick, dtype=int) - 8] = False
        return self.matrix[np.ix_(rows, rows)]


class Cycle:
    """z = [D x, dx/dθ, w, cos θ, sin θ, 1], D = diag(ω_i/Ω), w = T−kt q_t in stick."""

    def __init__(self, basis, hz, preload, phase, modes, *, fixed_stick=()):
        if not 0 < hz < np.inf or len(modes) != 8 or np.shape(preload) != (8,):
            raise ValueError("Expected a positive frequency and eight joint states")
        self.basis = basis
        self.fixed_stick = fixed_stick
        self.phase, self.modes, self.p = phase, modes, np.asarray(preload)
        self.n = n = len(basis.values)
        self.size = 2 * n + 8
        w = tau * hz
        self.freq = d = np.sqrt(basis.values) / w
        self.damping = (ALPHA + BETA * basis.values) / w
        self.load = basis.load.reshape(8, 3, n)
        self.observe = basis.observe.reshape(8, 3, n)[:, 2] / d
        self.scale = 1e6 / w**2
        self.drive = self.scale * (EO4 @ self.load[:, 2])
        self.axial, self.normal = self.scale * self.load[:, :2].transpose(1, 2, 0)
        self.elastic, self.trial, self.memory = np.zeros((3, 8, self.size + 3))
        self.elastic[:, :n] = KT * self.load[:, 0] / d
        self.trial[:, :n] = KN * self.load[:, 1] / d
        self.trial[:, -1] = self.p
        self.memory[:, 2 * n : self.size] = np.eye(8)
        self.free = a = np.zeros((self.size + 3, self.size + 3))
        v = slice(n, 2 * n)
        a[:n, v] = np.diag(d)
        a[v, :n] = -np.diag(d)
        a[v, v] = -np.diag(self.damping)
        a[v, -3] = self.drive
        a[v, -1] = self.normal @ self.p
        a[-3, -2], a[-2, -3] = -1, 1
        self.de = self.elastic @ a
        self.dn = self.trial @ a

    def matrix(self, modes):
        """Continuous mechanical acceleration, conditional affine contact forces."""
        a = self.free.copy()
        closed = np.array([m != "open" for m in modes])
        stick = np.array([m == "elastic" for m in modes])
        sigma = np.array([SIGN.get(m, 0) for m in modes])
        shear = stick[:, None] * (self.elastic + self.memory) + MU * sigma[:, None] * self.trial
        a[self.n : 2 * self.n] -= self.axial @ shear + self.normal @ (closed[:, None] * self.trial)
        return a

    def switch(self, j, before, after):
        """Return a guard increasing through zero, and the new stick offset map."""
        zero = np.zeros(self.size + 3)
        e, n = self.elastic[j], self.trial[j]
        if before == "open" and (after == "elastic" or after in SIGN):
            return n, -e if after == "elastic" else zero
        if before in SIGN and after == "open":
            return -n, zero
        if before == "elastic" and after in SIGN:
            return SIGN[after] * (e + self.memory[j]) - MU * n, zero
        if before in SIGN and after == "elastic":
            return MU * self.dn[j] - SIGN[before] * self.de[j], SIGN[before] * MU * n - e
        raise ArithmeticError(f"Unsupported or simultaneous switch {before} -> {after}")

    def propagate(self, orbit, steps=0, *, sample=None, extrema=False):
        """Keep the forcing phase fixed. sample=(event, row) adds one pre-switch observable."""
        size = self.size
        if len(orbit.times) != len(orbit.changes) or np.shape(orbit.initial) != (size,):
            raise ValueError("Mismatch between state, switch times and contact sequence")
        z = np.r_[orbit.initial, np.cos(self.phase), np.sin(self.phase), 1.0]
        t = np.r_[0.0, orbit.times, tau]
        count = len(orbit.times)
        if not np.isfinite(t).all() or np.min(np.diff(t)) <= 1e-10:
            raise ArithmeticError("Overlapping or out-of-window events")
        modes = list(self.modes)
        if sample is not None and not (
            isinstance(sample[0], (int, np.integer))
            and 0 <= sample[0] < count
            and np.shape(sample[1]) == z.shape
        ):
            raise ValueError("Expected an event index and a linear row on the augmented state")
        r = np.empty(size + count + int(sample is not None))
        jac = np.empty((len(r), size + count))
        dz = np.zeros((len(z), size + count))
        dz[:size, :size] = np.eye(size)
        margin = np.inf
        opened = np.zeros(8)
        for k, width in enumerate(np.diff(t)):
            a = self.matrix(modes)
            if steps:
                margin = min(margin, self.check(a, z, modes, width, steps, extrema=extrema))
                opened += width * np.array([m == "open" for m in modes])
            transfer = expm(width * a)
            z = transfer @ z
            dz = transfer @ dz
            rate = a @ z
            if k:
                dz[:, size + k - 1] -= rate
            if k == count:
                break
            dz[:, size + k] += rate
            j, after = orbit.changes[k]
            before = modes[j]
            guard, reset = self.switch(j, before, after)
            r[size + k] = guard @ z
            jac[size + k] = guard @ dz
            if sample is not None and k == sample[0]:
                r[-1] = sample[1] @ z
                jac[-1] = sample[1] @ dz
            if steps:
                self.check_switch(j, before, after, z, guard @ rate)
            # A non-sticking contact has no independent memory.
            row = 2 * self.n + j
            z[row] = reset @ z
            dz[row] = reset @ dz
            modes[j] = after
        if tuple(modes) != self.modes:
            raise ArithmeticError("Cycle did not return to the initial modes")
        r[:size] = z[:size] - orbit.initial
        jac[:size] = dz[:size]
        if not np.isfinite(r).all() or not np.isfinite(jac).all():
            raise ArithmeticError("Non-finite return or derivative")
        return r, jac, margin, opened / tau

    def check_switch(self, j, before, after, z, rate):
        if not rate > 1e-8:
            raise ArithmeticError("Grazing or reversed switch")
        de, dn = self.de[j] @ z, self.dn[j] @ z
        if before == "open":
            margin = MU * dn - abs(de) if after == "elastic" else SIGN[after] * de - MU * dn
        elif after == "open":
            margin = SIGN[before] * de - MU * dn
        else:
            margin = self.trial[j] @ z
        if not margin > 1e-8:
            raise ArithmeticError("Competing separation and friction switch")

    def check(self, a, z, modes, width, steps, *, extrema=False):
        """Inspect every segment, including ones shorter than one nominal step."""
        count = max(8, int(np.ceil(width * steps / tau)))
        dt = width / (count + 1)
        inc = expm(dt * a)
        nodes = np.empty((count + 2, len(z)))
        nodes[0] = z
        for i in range(1, len(nodes)):
            nodes[i] = inc @ nodes[i - 1]
        path = nodes[1:-1]
        normal = path @ self.trial.T
        force = path @ (self.elastic + self.memory).T
        de, dn = path @ self.de.T, path @ self.dn.T
        margin = np.inf
        for j, m in enumerate(modes):
            n = normal[:, j]
            margin = min(margin, np.min(-n if m == "open" else n))
            if m == "elastic":
                margin = min(margin, np.min(MU * n - abs(force[:, j])))
            elif m in SIGN:
                margin = min(margin, np.min(SIGN[m] * de[:, j] - MU * dn[:, j]))
        if not margin > 0:
            raise ArithmeticError(f"Missed contact switch, sampled margin {margin:.4g}")
        if extrema:
            # 闭合段找 N* 极小值，分离段找极大值。Endpoint zeros alone are not events.
            sign = np.array([-1 if mode == "open" else 1 for mode in modes])
            rate = (nodes @ self.dn.T) * sign
            for i, j in zip(*np.nonzero((rate[:-1] < 0) & (rate[1:] >= 0)), strict=True):
                left = nodes[i]

                def derivative(t):
                    return self.dn[j] @ (expm(t * a) @ left)

                root = brentq(derivative, 0, dt)
                value = sign[j] * (self.trial[j] @ (expm(root * a) @ left))
                if not value > 0:
                    raise ArithmeticError(f"Missed normal extremum at joint {j + 1}: {value:g} N")
                margin = min(margin, value)
        return margin

    def shoot(self, orbit, *, steps=2048, tol=2e-10, maxiter=8, extrema=False):
        """Correct state and timing together. A reordering between joints is recorded."""
        if steps < 16 or not 0 < tol < 1e-6 or not maxiter > 0:
            raise ValueError("Invalid cycle inspection or Newton controls")
        size = self.size
        switching = {j for j, _ in orbit.changes}
        if any(j in switching or self.modes[j] != "elastic" for j in self.fixed_stick):
            raise ValueError("Only permanently sticking joints can have a fixed offset")
        locked = 2 * self.n + np.asarray(self.fixed_stick, dtype=int)
        reversal = 0
        for _ in range(maxiter):
            r, jac, _, _ = self.propagate(orbit)
            if np.max(abs(r)) <= tol:
                break
            jac[:size, :size] -= np.eye(size)
            # 只约束校正量 / Δw=0 during Newton. Preserve the neutral direction in DP.
            if len(locked):
                jac[locked] = 0.0
                jac[locked, locked] = 1.0
                r[locked] = 0.0
            correction = np.linalg.solve(jac, -r)
            times = orbit.times + correction[size:]
            changes = orbit.changes
            if np.any(np.diff(times) <= 0):
                rank = np.argsort(times)
                for j in range(8):
                    ids = rank[[changes[i][0] == j for i in rank]]
                    if np.any(np.diff(ids) <= 0):
                        raise ArithmeticError("A joint changed its event sequence")
                reversal += 1
                times = times[rank]
                changes = tuple(changes[i] for i in rank)
            orbit = Orbit(orbit.initial + correction[:size], times, changes)
        else:
            raise ArithmeticError(f"Shooting did not close: {np.max(abs(r)):.4g}")
        r, jac, margin, opened = self.propagate(orbit, steps=steps, extrema=extrema)
        ff, ft = jac[:size, :size], jac[:size, size:]
        gf, gt = jac[size:, :size], jac[size:, size:]
        # dθ/dz₀ = −g_θ⁻¹g_z. Holding event times fixed gives only ff.
        return Return(
            orbit,
            ff - ft @ np.linalg.solve(gt, gf),
            ff,
            float(np.max(abs(r))),
            reversal,
            margin,
            opened,
            self.fixed_stick,
        )

    def perturb(self, orbit, direction):
        """Fix the perturbed initial state and correct only the event phases."""
        times = orbit.times.copy()
        for _ in range(6):
            trial = Orbit(orbit.initial + direction, times, orbit.changes)
            r, jac, _, _ = self.propagate(trial)
            g = r[self.size :]
            if np.max(abs(g)) < 1e-12:
                self.propagate(trial, steps=512)
                return trial.initial + r[: self.size]
            times -= np.linalg.solve(jac[self.size :, self.size :], g)
        raise ArithmeticError("Perturbed crossing times did not converge")


@dataclass
class Replay:
    end: np.ndarray
    amplitude: np.ndarray
    opening: np.ndarray
    loss: np.ndarray
    work_error: float
    transitions: tuple
    coefficients: np.ndarray | None = None


def fourier_ports(values, phase, order):
    """[step, joint, component] → HB layout. Remove the arbitrary section phase."""
    if not isinstance(order, int) or not 0 < 2 * order < len(values):
        raise ValueError("Specify a positive order below Nyquist")
    rows = np.fft.rfft(values, axis=0, norm="forward")[: order + 1]
    rows[1:] *= (2 * np.exp(-1j * phase * np.arange(1, order + 1)))[:, None, None]
    return np.stack((rows.real, -rows.imag), axis=2).swapaxes(0, 1)


def newmark(cycle, initial, steps, *, locate=True, order=None):
    """Independent average-acceleration replay, no HB forces or prescribed switch times."""
    if not isinstance(steps, int) or steps < 16:
        raise ValueError("Use at least 16 uniform steps")
    s = cycle
    n = s.n
    d = s.freq
    x, v, memory = np.split(initial.copy(), [n, 2 * n])
    h = tau / steps
    dt = h / 2
    inverse = 1 / (1 + dt * (s.damping + dt * d * d))
    e = s.elastic[:, :n]
    b = s.trial[:, :n]
    raw = s.p + b @ x
    normal = np.maximum(0, raw)
    stick = np.array([m == "elastic" for m in s.modes])
    sigma = np.array([SIGN.get(m, 0) for m in s.modes])
    shear = np.where(stick, e @ x + memory, MU * sigma * normal)
    phase = s.phase + np.arange(steps + 1) * h
    drive = np.cos(phase)
    a = -d * x - s.damping * v + s.drive * drive[0] - s.axial @ shear - s.normal @ (normal - s.p)
    trace = np.empty((steps + 1, n))
    vel = np.empty_like(trace)
    traction = np.empty((steps + 1, 8))
    status = np.empty((steps + 1, 8), dtype=np.int8)
    trace[0], vel[0], traction[0] = x, v, shear
    status[0] = np.where(normal > 0, sigma, 2)
    for i in range(1, steps + 1):
        rhs = v + dt * (a - d * (x + dt * d * v) + s.drive * drive[i])
        tn, nn = shear, normal
        for _ in range(20):
            u = inverse * (rhs - dt * (s.axial @ tn + s.normal @ (nn - s.p)))
            y = x + dt * d * (v + u)
            next_raw = s.p + b @ y
            pn = np.maximum(0, next_raw)
            trial = shear + e @ (y - x)
            if locate:
                # 重接触从零剪力开始 / Only accumulate slip after recontact.
                entering = (raw < 0) & (pn > 0)
                if entering.any():
                    trial[entering] *= pn[entering] / (pn[entering] - raw[entering])
            pt = np.clip(trial, -MU * pn, MU * pn)
            if max(np.max(abs(pn - nn)), np.max(abs(pt - tn))) < 1e-13:
                break
            tn, nn = pt, pn
        else:
            raise ArithmeticError("Newmark contact iteration failed")
        x, v, shear, normal = y, u, pt, pn
        raw = next_raw
        a = (
            -d * x
            - s.damping * v
            + s.drive * drive[i]
            - s.axial @ shear
            - s.normal @ (normal - s.p)
        )
        trace[i], vel[i], traction[i] = x, v, shear
        status[i] = np.where(pn > 0, np.sign(trial - pt), 2)
    end = np.r_[x, v, np.where(stick, shear - e @ x, 0.0)]
    axial = trace[:-1] @ s.observe.T
    amplitude = 2 * abs(np.fft.rfft(axial, axis=0)[1]) / steps
    # Same linear interpolation in both runs, independent of the update above.
    pressure = trace @ b.T + s.p
    left, right = pressure[:-1], pressure[1:]
    fraction = (left < 0).astype(float)
    hit = (left < 0) != (right < 0)
    fraction[hit] = -np.minimum(left[hit], right[hit]) / abs(right[hit] - left[hit])
    opening = fraction.mean(axis=0)

    def mean(z):
        return (z[1:] + z[:-1]) / 2

    loss = np.sum(mean(traction) * (np.diff(trace @ e.T, axis=0) / KT), axis=0)
    speed = mean(vel)
    work = h * (mean(drive) @ (speed @ s.drive)) / s.scale
    viscous = h * np.sum(speed**2 * s.damping) / s.scale
    defect = abs(work - viscous - loss.sum()) / max(abs(work), 1e-12)
    labels = {0: "elastic", -1: "negative", 1: "positive", 2: "open"}
    times, joints = np.nonzero(np.diff(status, axis=0))
    transitions = tuple(
        (int(j), labels[status[t + 1, j]]) for t, j in zip(times, joints, strict=True)
    )
    coeff = None
    if order is not None:
        ports = trace[:-1] @ np.vstack([e / KT, b / KN]).T
        coeff = fourier_ports(ports.reshape(steps, 2, 8).swapaxes(1, 2), s.phase, order)
    return Replay(end, amplitude, opening, loss, float(defect), transitions, coeff)


@dataclass
class Fold:
    hz: float
    cycle: Cycle
    shot: Return
    singular: float
    next_singular: float
    crossing: float
    curvature: float
    direction: np.ndarray

    def fixed(self, delta_hz, side):
        """Correct one nearby point at fixed frequency, keeping the local event sequence."""
        if side not in (-1, 1) or not delta_hz / self.curvature > 0:
            raise ValueError("Expected a root on the local two-solution side of the fold")
        a = self.cycle
        orbit = self.shot.orbit
        amp = side * np.sqrt(delta_hz / self.curvature)
        initial = np.r_[orbit.initial, orbit.times] + amp * self.direction
        cycle = Cycle(a.basis, self.hz + delta_hz, a.p, a.phase, a.modes)
        guess = Orbit(initial[: a.size], initial[a.size :], orbit.changes)
        shot = cycle.shoot(guess, tol=2e-13)
        displ = np.r_[shot.orbit.initial - orbit.initial, shot.orbit.times - orbit.times]
        if shot.reversal or side * (displ @ self.direction) <= 0:
            raise ArithmeticError("Root changed sides or event order")
        return cycle, shot


def fold(modes, hz, preload, seed, *, fixed_start=True, df=0.005, dv=1e-6, tol=2e-12, maxiter=8):
    """Jointly solve the physical event equations and their simple rank loss.

    s=(z0,times), F=(z(T)-z0,guards), J=F_s. For a simple smallest singular
    value, dσ=uᵀ(dJ)v. Use a central difference of J along v, with Hessian
    symmetry, to obtain the entire row of derivatives in only two evaluations.
    With fixed_start=False use a nearby HB fold as the initial augmented state.
    A change of discretization may put the old frequency beyond the new fold.
    """
    if not (0 < df < hz and 0 < dv < 1 and 0 < tol < 1e-6 and maxiter > 0):
        raise ValueError("Invalid frequency, differences or tolerance")
    if fixed_start:
        _, first, start = modes.seed(hz, preload, seed)
        orbit = first.shoot(start, tol=tol).orbit
    else:
        first, orbit = modes.initial(hz, preload, seed)
    size = first.size
    y = np.r_[orbit.initial, orbit.times]

    def equations(z, f):
        model = Cycle(modes, f, preload, first.phase, first.modes)
        trial = Orbit(z[:size], z[size:], orbit.changes)
        residual, jac, _, _ = model.propagate(trial)
        jac[:size, :size] -= np.eye(size)
        return residual, jac

    for _ in range(maxiter):
        r, j = equations(y, hz)
        left, values, right = np.linalg.svd(j)
        u, v = left[:, -1], right[-1]
        if values[-2] <= 100 * tol:
            raise ArithmeticError("A simple nullspace is required")
        rm, jm = equations(y, hz - df)
        rp, jp = equations(y, hz + df)
        rf = (rp - rm) / (2 * df)
        jf = (jp - jm) / (2 * df)
        _, jm = equations(y - dv * v, hz)
        _, jp = equations(y + dv * v, hz)
        row = u @ ((jp - jm) / (2 * dv))
        if max(np.max(abs(r)), values[-1]) <= tol:
            break
        aug = np.block([[j, rf[:, None]], [row[None, :], np.array([[u @ jf @ v]])]])
        delta = np.linalg.solve(aug, -np.r_[r, values[-1]])
        y += delta[:-1]
        hz += delta[-1]
    else:
        raise ArithmeticError("Event fold did not converge")
    crossing = u @ rf
    if min(abs(crossing), abs(row @ v)) < 1e-9:
        raise ArithmeticError("Unresolved transversality or curvature")
    model = Cycle(modes, hz, preload, first.phase, first.modes)
    result = model.shoot(Orbit(y[:size], y[size:], orbit.changes), tol=tol)
    if np.min(abs(np.linalg.eigvals(result.matrix) - 1)) > 1e-7:
        raise ArithmeticError("No resolved +1 multiplier")
    return Fold(
        float(hz),
        model,
        result,
        float(values[-1]),
        float(values[-2]),
        float(abs(crossing)),
        float(-(row @ v) / (2 * crossing)),
        v.copy(),
    )


def changed_joints(orbit, replay):
    """Which contacts changed transition sequence? Return one-based joint labels."""

    def labels(path, j):
        return [mode for k, mode in path if k == j]

    return tuple(
        j + 1 for j in range(8) if labels(orbit.changes, j) != labels(replay.transitions, j)
    )


def same_sequence(orbit, replay):
    """Allow interleaving changes between contacts, but no change on an individual joint."""
    return not changed_joints(orbit, replay)


class EventMismatch(ArithmeticError):
    """The replay no longer follows the reference orbit's switching sequence."""


def gain(cycle, shot, steps=8192, *, neutral=False, eps=1e-6, locate=True):
    """Finite perturbation of the independent, unscheduled one-cycle integration.

    For a complex eigenvector use two real experiments. Return the multiplier,
    measured norm gain and ||DP_Newmark v − λv||₂ for a unit eigenvector.
    """
    if not 0 < eps < np.inf:
        raise ValueError("Expected a finite positive perturbation")
    values, vectors = np.linalg.eig(shot.matrix)
    i = np.argmin(abs(values - 1)) if neutral else np.argmax(abs(values))
    lam, direction = values[i], vectors[:, i]
    total = np.zeros(cycle.size, dtype=complex)
    for scale, d in ((1.0, direction.real), (1j, direction.imag)):
        if np.linalg.norm(d) < 1e-12:
            continue
        for sign in (-1, 1):
            u = shot.orbit.initial + sign * eps * d
            check = newmark(cycle, u, steps, locate=locate)
            changed = changed_joints(shot.orbit, check)
            if changed:
                raise EventMismatch(
                    f"A Newmark perturbation changed or missed an event at joints {changed}, "
                    f"step count {steps}, signed perturbation {sign * eps:g}"
                )
            total += sign * scale * check.end
    total /= 2 * eps
    return lam, float(np.linalg.norm(total)), float(np.linalg.norm(total - lam * direction))
