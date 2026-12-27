"""Event shooting on a four-node chain with an open interval each period."""

import argparse
from math import tau

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq, root

from nhp.forces.analytic.friction import prepare
from nhp.tools.Results import write_csv
from research.sparse_solvers.contact_branch import CASES, trace
from research.sparse_solvers.contact_harmonics import chain
from research.sparse_solvers.run import record

SIGNS = {"positive": 1, "negative": -1}
SIZE = 16


def _seed(law, omega, x, d):
    """Cut the cycle inside the longest gap. The initial traction then has no memory."""
    # Only panel endpoints supply a seed. No dense F′ is needed at high order.
    p = prepare(law, np.stack((d.real, -d.imag), axis=1), None, matrix_free=True)
    panels = [(a, b, mode) for a, b, mode, *_ in p.panels(0)]
    gaps = [(b - a, i) for i, (a, b, mode) in enumerate(panels) if mode == "open"]
    if not gaps or len(panels) == 1:
        raise ValueError("Need at least one recontact and an open interval")
    _, cut = max(gaps)
    start = sum(panels[cut][:2]) / 2
    panels = panels[cut + 1 :] + panels[: cut + 1]
    modes = ["open"] + [mode for _, _, mode in panels]
    phases = [start + (a - start) % tau for a, _, _ in panels]
    h = np.arange(len(x))
    phase = np.exp(1j * np.outer([start, *phases], h))
    states = np.hstack(((phase @ x).real, ((1j * h * omega * phase) @ x).real))
    return start, modes, np.r_[states.ravel(), phases]


class _Cycle:
    """State z = (x, v, cos θ, sin θ, 1, T). T is only needed during stick."""

    def __init__(self, law, omega, start, modes, *, drive=1):
        if not 0 < omega < np.inf or not 0 < law.ky < np.inf:
            raise ValueError("Expected positive finite frequency and normal stiffness")
        if len(modes) < 3 or modes[0] != "open" or modes[-1] != "open":
            raise ValueError("Choose a section inside an open interval")
        self.omega = omega
        if drive not in (1, 2):
            raise ValueError("Use the first or second forcing harmonic")
        self.drive = drive
        fe, ports, loads = chain(4)
        vt, vn = ports.toarray().T
        # Unit mass. 正预载静力已在基准平衡中扣除。
        a = np.zeros((SIZE + 4, SIZE + 4))
        a[:8, 8:16] = np.eye(8)
        a[8:16, :8], a[8:16, 8:16] = -fe.K.toarray(), -fe.C.toarray()
        a[8:16, 16:18] = loads.toarray()
        a[16, 17], a[17, 16] = -drive * omega, drive * omega
        a[8:16, -2] = max(law.n0, 0) * vn
        normal = np.zeros(len(a))
        normal[:8], normal[-2] = law.ky * vn, law.n0
        shear = np.eye(len(a))[-1]
        self.normal, self.mu = normal, law.mu
        self.rate = np.zeros(len(a))
        self.rate[8:16] = law.kx * vt / omega
        self.modes, self.start = modes, start
        self.n = SIZE * len(modes)
        self.kn = law.ky
        self.matrices = {"open": a / omega}
        a[8:16] -= np.outer(vn, normal)
        for mode, sign in SIGNS.items():
            slide = a.copy()
            slide[8:16] -= np.outer(vt, sign * law.mu * normal)
            self.matrices[mode] = slide / omega
        a[8:16] -= np.outer(vt, shear)
        a[-1, 8:16] = law.kx * vt
        self.matrices["elastic"] = a / omega
        self.guards = []
        for mode, after in zip(modes, modes[1:]):
            if mode == "open" and (after in SIGNS or after == "elastic"):
                guard = normal
            elif mode == "elastic" and after in SIGNS:
                guard = SIGNS[after] * shear - law.mu * normal
            elif mode in SIGNS and after == "elastic":
                # 滑移释放时切向试算速率追上摩擦界的变化率。
                guard = SIGNS[mode] * self.rate - law.mu * (normal @ self.matrices[mode])
            elif mode in SIGNS and after == "open":
                guard = normal
            else:
                raise ValueError(f"Unsupported or simultaneous transition {mode} -> {after}")
            self.guards.append(guard)

    def lift(self, i, state, left):
        """重接从零切力开始，滑移后重新粘着继承上一个摩擦界的切力。"""
        phase = self.drive * left
        z = np.r_[state, np.cos(phase), np.sin(phase), 1.0, 0.0]
        if self.modes[i] == "elastic" and self.modes[i - 1] in SIGNS:
            z[-1] = SIGNS[self.modes[i - 1]] * self.mu * (self.normal @ z)
        return z

    def segment(self, i, state, left, right, samples=0, report=None):
        """Exact endpoint. Include the two absolute phase derivatives and shear reset."""
        width = right - left
        if not abs(width) <= 2 * tau:
            raise ArithmeticError("Shooting step left the phase window")
        mode = self.modes[i]
        a = self.matrices[mode]
        z = self.lift(i, state, left)
        transfer = expm(a * width)
        dx = transfer[:, :SIZE]
        if mode == "elastic" and self.modes[i - 1] in SIGNS:
            # T₀ = σ μ N(x₀), hence dT₀/dx₀ contributes a rank-one update.
            dx = dx + np.outer(
                transfer[:, -1], SIGNS[self.modes[i - 1]] * self.mu * self.normal[:SIZE]
            )
        end = transfer @ z
        dr = a @ end
        # 外力相位为 mθ。The initial phase derivative also carries the drive index.
        dl = self.drive * (transfer[:, 16:18] @ np.array([-z[17], z[16]])) - dr
        if samples:
            if width <= 0:
                raise ArithmeticError("Events are not in increasing order")
            if (
                mode == "elastic"
                and self.modes[i - 1] == "open"
                and self.mu * (self.normal @ a @ z) <= abs(self.rate @ z)
            ):
                raise ArithmeticError("Stick inadmissible at recontact")
            if mode == "open":
                if i == 0 and not self.normal @ z < 0:
                    raise ArithmeticError("Cut must be inside a gap")
                if i == len(self.guards) and not self.normal @ end < 0:
                    raise ArithmeticError("End of cycle outside the gap")
            if mode in SIGNS and self.modes[i - 1] == "open":
                if SIGNS[mode] * (self.rate @ z) <= self.mu * (self.normal @ a @ z):
                    raise ArithmeticError("Immediate slip inadmissible at recontact")
            self.check(mode, a, z, left, width, samples, report)
            if i < len(self.guards):
                sign = -1 if mode in SIGNS else 1
                if sign * (self.guards[i] @ dr) <= 1e-8:
                    raise ArithmeticError("Grazing or reversed crossing")
                if mode != "open":
                    self.check_exit(i, end)
        return end, dx, dl, dr

    def check_exit(self, i, end):
        """The other guard must stay inactive at a contact-mode switch.

        释放与分离同时发生时，即便所选事件横穿，也不能沿单一模式求导。
        """
        mode = self.modes[i]
        if self.modes[i + 1] == "open":
            speed = self.normal @ self.matrices[mode] @ end
            margin = SIGNS[mode] * (self.rate @ end) - self.mu * speed
        else:
            margin = self.normal @ end
        if not margin > 1e-8:
            raise ArithmeticError("Competing separation and friction switch")

    def match(self, u):
        """First block = E − x₀. G contains the interior matches and event equations."""
        states = u[: self.n].reshape(-1, SIZE)
        edges = np.r_[self.start, u[self.n :], self.start + tau]
        r, jac = np.zeros_like(u), np.zeros((len(u), len(u)))
        for i, state in enumerate(states):
            end, dx, dl, dr = self.segment(i, state, edges[i], edges[i + 1])
            j = (i + 1) % len(states)
            src = slice(i * SIZE, (i + 1) * SIZE)
            dst = slice(j * SIZE, (j + 1) * SIZE)
            derivative = np.zeros((len(end), len(u)))
            derivative[:, src] = dx
            if i:
                derivative[:, self.n + i - 1] = dl
            if j:
                col = self.n + i
                derivative[:, col] = dr
                # Scale traction to displacement during iteration. Recheck raw forces later.
                guard = self.guards[i] / self.kn
                r[col], jac[col] = guard @ end, guard @ derivative
            r[dst] = end[:SIZE] - states[j]
            jac[dst] = derivative[:SIZE]
            jac[dst, dst] -= np.eye(SIZE)
        return r, jac

    def check(self, mode, a, z, left, width, samples, report):
        """Sample each segment independently, even during very short slip."""
        step = expm(a * (width / (samples + 1)))
        initial = z
        path = np.empty((samples, len(z)))
        for i in range(samples):
            z = step @ z
            path[i] = z
        n = path @ self.normal
        margin = -n if mode == "open" else n
        if mode == "open":
            # Check stationary maxima between samples. 窄的二次接触可能落在两个采样点间。
            rate = self.normal @ a

            # Include both end cells. Recompute from the exact segment start.
            def at(t):
                return expm(a * t) @ initial

            slope = np.r_[rate @ initial, path @ rate, rate @ at(width)]
            grid = np.linspace(0.0, width, samples + 2)
            for j in np.flatnonzero((slope[:-1] >= 0) & (slope[1:] < 0)):
                a0, b0 = grid[j : j + 2]
                if not rate @ at(a0) >= 0 >= rate @ at(b0):
                    raise ArithmeticError("Unresolved open stationary point")
                t = brentq(lambda t: rate @ at(t), a0, b0)
                peak = self.normal @ at(t)
                if report is not None and (report["gap_peak"] is None or peak > report["gap_peak"]):
                    report.update(gap_peak=peak, gap_phase=(left + t) % tau)
                if not peak < -1e-8:
                    raise ArithmeticError(f"Invalid open interval, stationary normal {peak:.6g}")
        if mode == "elastic":
            margin = np.minimum(margin, self.mu * n - abs(path[:, -1]))
        if mode in SIGNS:
            rate = SIGNS[mode] * self.rate - self.mu * (self.normal @ a)
            margin = np.minimum(margin, path @ rate)
        if not np.all(margin > 0):
            raise ArithmeticError(f"Invalid {mode} interval, minimum margin {margin.min():.5g}")

    def replay(self, u, samples, report=None):
        """Reintegrate without substituting the fitted interior states or scaled guards."""
        edges = np.r_[self.start, u[self.n :], self.start + tau]
        state = u[:SIZE]
        worst = 0.0
        for i, (left, right) in enumerate(zip(edges, edges[1:])):
            end, *_ = self.segment(i, state, left, right, samples, report)
            state = end[:SIZE]
            if i < len(self.guards):
                worst = np.maximum(worst, abs(self.guards[i] @ end))
        return np.max(abs(state - u[:SIZE])), worst

    def flow(self, u):
        """Fixed-phase variational map without the shooting Jacobian.

        连续力使机械扰动跨事件连续。重接进入粘着，δθ = −δN*/N*′，
        δT = −T′δθ。滑移释放时两侧切力速率相同，继承 σμδN*。
        Only use on a verified cycle cut inside a gap, away from grazing.
        """
        edges = np.r_[self.start, u[self.n :], self.start + tau]
        state = u[:SIZE]
        phi = np.eye(SIZE)
        for i, mode in enumerate(self.modes):
            z = self.lift(i, state, edges[i])
            a = self.matrices[mode]
            transfer = expm(a * (edges[i + 1] - edges[i]))
            # Time, forcing phase and the affine coordinate are fixed.
            perturbation = np.zeros((len(z), SIZE))
            perturbation[:SIZE] = phi
            if mode == "elastic":
                before = self.modes[i - 1]
                if before == "open":
                    speed = self.normal @ a @ z
                    if not speed > 1e-8:
                        raise ArithmeticError("Nontransverse stick entry")
                    scale = (self.rate @ z) / speed
                    if not abs(scale) < self.mu:
                        raise ArithmeticError("Inadmissible stick entry")
                else:
                    scale = SIGNS[before] * self.mu
                perturbation[-1] = scale * (self.normal[:SIZE] @ phi)
            phi = transfer[:SIZE] @ perturbation
            state = transfer[:SIZE] @ z
        return phi

    def advance(self, u, dx):
        """Fix x₀ + δx and solve only G. Never reimpose periodicity on perturbations."""
        size = np.max(abs(dx))
        if not 0 < size < np.inf:
            raise ValueError("Use a finite nonzero initial perturbation")
        initial = u[:SIZE] + dx

        def events(v):
            r, jac = self.match(np.r_[initial, v])
            return r[SIZE:], jac[SIZE:, SIZE:]

        result = root(events, u[SIZE:], jac=True, tol=1e-11)
        trial = np.r_[initial, result.x]
        r, _ = self.match(trial)
        # The internal defect is divided by the initial perturbation in a difference.
        if not np.max(abs(r[SIZE:])) < min(1e-11, 5e-5 * size):
            raise ArithmeticError("Event correction failed at perturbed initial state")
        edges = np.r_[self.start, trial[self.n :], self.start + tau]
        if np.min(np.diff(edges)) <= 0:
            raise ArithmeticError("Perturbation changed the event ordering")
        # Reject perturbations that leave the assumed sequence.
        _, guard = self.replay(trial, 32)
        if not guard < 1e-8:
            raise ArithmeticError("Perturbed guard residual failed")
        return r[:SIZE] + initial

    def difference(self, u, step):
        columns = [self.advance(u, v) - self.advance(u, -v) for v in step * np.eye(SIZE)]
        return np.column_stack(columns) / (2 * step)


def _radius(phi):
    return float(max(abs(np.linalg.eigvals(phi))))


def _difference_pair(cycle, u, *, levels=13):
    """Choose h from adjacent return maps alone, before looking at the analytic tangent.

    近掠碰时相同的初值扰动会引发更大的事件平移。要求相邻两档中心差分
    既保留事件次序，又在矩阵和谱半径上独立趋稳。步长预算耗尽就拒绝。
    """

    def stable(a, b):
        change = np.linalg.norm(b - a) / np.linalg.norm(b)
        if change < 3e-5 and abs(_radius(b) - _radius(a)) < 3e-5:
            return change
        return None

    previous = coarse = None
    reason = "no stable adjacent pair"
    for j in range(levels):
        h = 2e-7 / 2**j
        try:
            fine = cycle.difference(u, h)
        except ArithmeticError as exc:
            previous = coarse = None
            reason = str(exc)
            continue
        if not np.isfinite(fine).all() or not np.linalg.norm(fine) > 0:
            raise ArithmeticError("Invalid perturbed return map")
        if coarse is not None:
            change = stable(coarse, fine)
            if change is not None:
                return coarse, fine, h, change, "central"
            reason = "no stable adjacent pair"
            if j == levels - 1 and previous is not None:
                # Use only three consecutive successful perturbations. A smooth h²
                # error should shrink by about 4 without reversing direction.
                earlier, later = coarse - previous, fine - coarse
                ratio = np.linalg.norm(later) / np.linalg.norm(earlier)
                if 0.125 <= ratio <= 0.5 and np.vdot(earlier, later) > 0:
                    a, b = coarse + earlier / 3, fine + later / 3
                    change = stable(a, b)
                    if change is not None:
                        return a, b, h, change, "richardson"
        previous, coarse = coarse, fine
    raise ArithmeticError(f"Unresolved return-map difference: {reason}")


def diagnose(case, x, d, k, *, samples=512, difference=False):
    """HB supplies an event sequence and an initial guess, not the return map."""
    if samples < 32 or not 0 < k < np.inf:
        raise ValueError("Use positive finite stiffness and at least 32 samples per segment")
    start, modes, seed = _seed(case.law(case.target), case.omega, x, d)
    cycle = _Cycle(case.law(k), case.omega, start, modes)
    return _audit(case, cycle, seed, samples=samples, difference=difference, correct=True)


def _audit(case, cycle, seed, *, samples, difference=False, correct=False):
    """Only report multipliers after a full replay and event consistency checks."""
    modes, start = cycle.modes, cycle.start
    row = dict(
        order=case.order,
        seed_k=case.target,
        k=cycle.kn,
        impacts=modes.count("open") - 1,
        defect=None,
        min_width=None,
        closure=None,
        guard=None,
        gap_peak=None,
        gap_phase=None,
        slip=None,
        radius=None,
        leading_real=None,
        leading_imag=None,
        plus_one_distance=None,
        growth=None,
        fd_coarse=None,
        fd_fine=None,
        fd_radius=None,
        fd_step=None,
        fd_scheme=None,
        fd_change=None,
        flow_error=None,
        flow_radius=None,
        passed=False,
        error="",
    )
    try:
        u = seed
        if correct:
            u = root(
                cycle.match, seed, method="lm", jac=True, tol=1e-12, options={"maxiter": 120}
            ).x
        r, jac = cycle.match(u)
        row["defect"] = np.max(abs(r))
        widths = np.diff(np.r_[start, u[cycle.n :], start + tau])
        row["min_width"] = min(widths)
        if not row["defect"] < 1e-11:
            raise ArithmeticError("Multiple shooting did not close")
        if not row["min_width"] > 1e-9:
            raise ArithmeticError("Collapsed or reversed interval")
        row["closure"], row["guard"] = cycle.replay(u, 0)
        if not (row["closure"] < 1e-9 and row["guard"] < 1e-8):
            raise ArithmeticError("Full cycle or unscaled event residual failed")
        cycle.replay(u, samples, row)
        # 消去事件时刻和中间状态。Restore I because the first residual is E − x₀.
        phi = (
            jac[:SIZE, :SIZE]
            + np.eye(SIZE)
            - jac[:SIZE, SIZE:] @ np.linalg.solve(jac[SIZE:, SIZE:], jac[SIZE:, :SIZE])
        )
        spectrum = np.linalg.eigvals(phi)
        leading = spectrum[np.argmax(abs(spectrum))]
        rho = float(abs(leading))
        if not 0 < rho < np.inf:
            raise ArithmeticError("Invalid multiplier radius")
        flow = cycle.flow(u)
        row["flow_error"] = np.linalg.norm(flow - phi) / np.linalg.norm(phi)
        row["flow_radius"] = _radius(flow)
        if not (row["flow_error"] < 1e-6 and abs(row["flow_radius"] - rho) < 1e-6):
            raise ArithmeticError("Segment flow differs from the eliminated shooting tangent")
        if difference:
            coarse, fine, row["fd_step"], row["fd_change"], row["fd_scheme"] = _difference_pair(
                cycle, u
            )
            row["fd_coarse"] = np.linalg.norm(coarse - phi) / np.linalg.norm(phi)
            row["fd_fine"] = np.linalg.norm(fine - phi) / np.linalg.norm(phi)
            row["fd_radius"] = _radius(fine)
            if not all(
                e < 1e-4 for e in (row["fd_coarse"], row["fd_fine"], abs(row["fd_radius"] - rho))
            ):
                raise ArithmeticError("Perturbed return map differs from tangent")
        row.update(
            slip=sum(w for w, m in zip(widths, modes) if m in SIGNS) / tau,
            radius=rho,
            leading_real=float(leading.real),
            leading_imag=float(abs(leading.imag)),
            plus_one_distance=min(abs(spectrum - 1)),
            growth=np.log(rho) * cycle.omega / tau,
            passed=True,
        )
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        row["error"] = str(exc)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=CASES, default=31)
    parser.add_argument("--stiffness", type=float, nargs="+", help="Defaults to the seed stiffness")
    parser.add_argument("--samples", type=int, default=512, help="Interior checks per segment")
    parser.add_argument("--difference", action="store_true", help="Refine the return-map check")
    args = parser.parse_args()
    case = CASES[args.case]
    with record("contact-shooting", vars(args)) as folder:
        branch, roots = trace(case)
        write_csv(folder / "branch.csv", branch)
        rows = []
        for k in args.stiffness or [case.target]:
            for side, out in zip(("out", "return"), roots, strict=True):
                row = diagnose(
                    case,
                    out.x,
                    out.displacement,
                    k,
                    samples=args.samples,
                    difference=args.difference,
                )
                rows.append(dict(side=side, **row))
                write_csv(folder / "shooting.csv", rows)
                value = row["radius"] if row["passed"] else row["error"]
                print(f"H{case.order} {side} k={k:g}  {value}", flush=True)


if __name__ == "__main__":
    main()
