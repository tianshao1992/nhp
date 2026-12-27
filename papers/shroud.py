"""八叶盘两切向叶冠 / Distributed contact on the tuned EO4 orbit."""

from contextlib import ExitStack
from dataclasses import dataclass
from math import pi, tau

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh

from nhp.fem import port_receptance
from nhp.forces.jenkins import Law, project
from nhp.harmonic.jenkins import Orbit, pairs, phasors, solve_jenkins
from nhp.models.ndcsi4 import shroud_map
from papers.disk import ALPHA, BETA, factor, geometry


@dataclass
class Sector:
    mass: sparse.csr_matrix
    stiffness: sparse.csr_matrix
    ports: sparse.csr_matrix  # [normal, radial, axial] per pair, then one drive row
    axial: np.ndarray

    def dynamic(self, omega):
        if omega == 0:
            return self.stiffness
        return (1 + 1j * BETA * omega) * self.stiffness + (
            1j * ALPHA * omega - omega**2
        ) * self.mass

    def direct(self, omega, solver="scipy", block=16):
        """只保留界面柔度 / Exact sparse response in µm/N, including the load."""
        with factor(self.dynamic(omega), solver) as solve:
            return 1e6 * port_receptance(solve, self.ports, block=block)

    def modes(self, solver="scipy", count=48):
        """Mass-normalized modes sampled at all ports, for a local frequency sweep."""
        k = self.stiffness
        with factor(k, solver) as solve:
            values, vectors = eigsh(
                k,
                k=count,
                M=self.mass,
                sigma=0,
                OPinv=LinearOperator(k.shape, matvec=solve, dtype=float),
                v0=np.random.default_rng(10).normal(size=k.shape[0]),
            )
        return values, self.ports @ vectors


def sectors(split):
    """Even and odd harmonics see different disk and shroud constraints."""
    x, _, _, fe, t0, t1, crown, area = geometry(split=split)
    weights = np.zeros((len(x), 1))
    for side in crown:
        weights[side] = area[:, None] / 2
    pair = []
    for parity, t in enumerate((t0 + t1, t0 - t1)):
        b = shroud_map(len(x), crown, pi * parity).real @ t
        m, k = ((t.T @ a @ t).tocsr() for a in (fe.M, fe.K))
        load = t.T @ (weights * [0.4, 0, 1]).ravel()
        axial = t.T @ (weights * [0, 0, 1]).ravel()
        pair.append(Sector(m, k, sparse.vstack((b, load[None]), format="csr"), axial))
    return pair, area, x[crown[1]]


@dataclass
class Surface:
    area: np.ndarray
    lift: sparse.csr_matrix

    def project(self, responses):
        """G = Lᵀ G_node L. The final port is driven at h=1 only."""
        n = self.lift.shape[1]
        g = np.empty((len(responses), n, n), complex)
        free = np.zeros((len(g), n), complex)
        for h, a in enumerate(responses):
            g[h] = self.lift.T @ a[:-1, :-1] @ self.lift
            if h == 1:
                free[h] = self.lift.T @ a[:-1, -1]
        return g, free

    def solve(self, responses, law, *, mix=1.0, initial=None):
        return solve_jenkins(*self.project(responses), self.area, law, mix=mix, initial=initial)


def surface(face, area, divisions):
    """等宽分区，边界按重叠面积分摊 / Zero selects the original nodal quadrature."""
    if divisions == 0:
        return Surface(area, sparse.eye(3 * len(area), format="csr"))
    n = int(np.sqrt(len(area))) - 1
    if not 1 <= divisions <= n or (n + 1) ** 2 != len(area):
        raise ValueError("Use 1..3*split bins per axis, or 0 for individual nodes")
    edges = np.linspace(0, n, divisions + 1)
    ij = []
    weights = area[:, None]
    for axis in (np.linalg.norm(face[:, :2], axis=1), face[:, 2]):
        index = n * (axis - axis.min()) / np.ptp(axis)
        i = np.rint(index)[:, None]
        if not np.allclose(i[:, 0], index, atol=1e-4, rtol=0):
            raise ValueError("Expected the rectangular H8 shroud lattice")
        ij.append(i)
        left, right = np.maximum(i - 0.5, 0), np.minimum(i + 0.5, n)
        overlap = np.diff(np.clip(edges, left, right)) / (right - left)
        weights = (weights[:, :, None] * overlap[:, None, :]).reshape(len(area), -1)
    if len(np.unique(np.hstack(ij), axis=0)) != len(area):
        raise ValueError("Duplicate shroud nodes")
    total = weights.sum(axis=0)
    lift = sparse.kron(weights / total, np.eye(3), format="csr")
    return Surface(total, lift)


def interpolate(base, modes, ref_hz, hz):
    """只近似频率增量 / Anchor each harmonic at its full FE receptance."""
    result = [base[0]]
    for h in range(1, len(base)):
        lam, shape = modes[h % 2]

        def flexibility(f):
            w = tau * f * h
            return 1e6 / (lam - w * w + 1j * w * (ALPHA + BETA * lam))

        delta = flexibility(hz) - flexibility(ref_hz)
        result.append(base[h] + (shape * delta) @ shape.T)
    return result


@dataclass
class Case:
    surface: Surface
    law: Law
    orbit: Orbit

    @property
    def axial(self):
        # EO4: high_z - (-low_z) equals twice the mean over both faces.
        return self.surface.area @ self.orbit.displacement[1, :, 2] / 2

    def metrics(self):
        w, a = self.surface.area, self.orbit
        return dict(
            axial_um=abs(self.axial),
            phase_deg=np.angle(self.axial, deg=True),
            open_points=np.count_nonzero(a.opened),
            open_area=w @ (a.opened > 0),
            open_area_time=w @ a.opened,
            open_max=a.opened.max(),
            slip_points=np.count_nonzero(a.slipped),
            slip_area=w @ a.slipped,
            work_uJ=a.work.sum(),
            history_N=a.defect.max(),
            iterations=a.iterations,
            violation_N=a.false_stick(self.law).max(),
        )


def _recover(frames, hz, cases, solver, block):
    """Re-solve net loads, without storing any unit-load fields. One factor per h."""
    actual = [np.zeros_like(c.orbit.displacement) for c in cases]
    checks = [dict(fe_N=0.0, jump_um=0.0, input_uJ=0.0, damping_uJ=0.0) for _ in cases]
    for h in range(max(map(len, actual))):
        omega = h * tau * hz
        frame = frames[h % 2]
        z = frame.dynamic(omega)
        b, load = frame.ports[:-1], frame.ports[-1].toarray().ravel()
        active = [i for i, q in enumerate(actual) if h < len(q)]
        with factor(z, solver) as solve:
            for j in range(0, len(active), block):
                indices = active[j : j + block]
                force = np.column_stack(
                    [cases[i].surface.lift @ cases[i].orbit.reaction[h].ravel() for i in indices]
                )
                rhs = (h == 1) * load[:, None] - b.T @ force
                fields = solve(rhs if h else rhs.real)
                for i, u, f in zip(indices, fields.T, rhs.T):
                    c, row = cases[i], checks[i]
                    jump = c.surface.lift.T @ (b @ u) * 1e6
                    actual[i][h] = jump.reshape(-1, 3)
                    row["fe_N"] = max(row["fe_N"], np.linalg.norm(z @ u - f))
                    row["jump_um"] = max(
                        row["jump_um"], np.max(abs(actual[i][h] - c.orbit.displacement[h]))
                    )
                    if h == 1:
                        row["input_uJ"] = -pi * 1e6 * (load @ u).imag
                        row["axial_error_um"] = abs(1e6 * (frame.axial @ u) - c.axial)
                    if h:
                        cu = ALPHA * (frame.mass @ u) + BETA * (frame.stiffness @ u)
                        row["damping_uJ"] += 1e6 * pi * h * omega * np.vdot(u, cu).real
    for c, a, row in zip(cases, actual, checks):
        # 由回代位移重新走一周期 / Re-project instead of trusting the HB reaction.
        k = np.array([c.law.kn, c.law.kt, c.law.kt])[:, None]
        shear = project(pairs(a.reshape(len(a), -1)) * k, c.law)[0]
        force = phasors(shear * c.surface.area[:, None, None])
        delta = force - c.orbit.reaction
        row["reaction_N"] = np.max(abs(delta))
        # Bound the full nonlinear residual without retaining the displacement fields.
        row["field_bound_N"] = row["fe_N"] + max(
            np.linalg.norm(frames[h % 2].ports[:-1].T @ (c.surface.lift @ df.ravel()))
            for h, df in enumerate(delta)
        )
        row["balance_uJ"] = abs(row["input_uJ"] - row["damping_uJ"] - c.orbit.work.sum())
    return checks


def recover(frames, hz, cases, solver="scipy", *, responses=None, block=16):
    """Yield the verified solution and diagnostics, retaining the first recovery error."""
    checks = _recover(frames, hz, cases, solver, block)
    for c, row in zip(cases, checks, strict=True):
        initial = row["jump_um"]
        if initial >= 2e-9 and responses is not None:
            # 单位载荷叠加与净载荷回代的舍入不同。Use the actual reaction for a correction.
            c, _ = correct(frames, hz, responses[: len(c.orbit.displacement)], c, solver)
            [row] = _recover(frames, hz, [c], solver, block)
        row["first_jump_um"] = initial
        if not (
            row["field_bound_N"] < 1e-6
            and row["reaction_N"] < 1e-7
            and row["jump_um"] < 2e-9
            and row["axial_error_um"] < 2e-9
            and row["balance_uJ"] < 1e-6
            and min(c.orbit.work) > -1e-9
            and max(c.orbit.defect) < 1e-10
        ):
            raise ArithmeticError(
                f"FE recovery failed for {c.law}, {len(c.surface.area)} patches: {row}"
            )
        yield c, row


def correct(frames, hz, responses, case, solver, *, limit=5):
    """全阶校正 / Apply the missing flexibility to the *actual* reaction only.

    Each step solves the same nonlinear equation with a new free response.
    Hold one sparse factor per harmonic (except the already exact DC).
    """
    surf, law = case.surface, case.law
    g, free = surf.project(responses)
    history = []
    with ExitStack() as stack:
        solves = []
        for h in range(1, len(responses)):
            z = frames[h % 2].dynamic(tau * hz * h)
            solves.append(stack.enter_context(factor(z, solver)))
        for step in range(limit + 1):
            shifted = free.copy()
            error = 0.0
            for h, solve in enumerate(solves, 1):
                rows = frames[h % 2].ports
                f = case.orbit.reaction[h].ravel()
                rhs = rows.T @ np.r_[-(surf.lift @ f), float(h == 1)]
                u = solve(rhs)
                q = 1e6 * (surf.lift.T @ (rows[:-1] @ u))
                error = max(error, np.max(abs(q - case.orbit.displacement[h].ravel())))
                shifted[h] = q + g[h] @ f
            history.append(error)
            if error < 1.8e-9:
                return case, history
            if step == limit:
                break
            case = Case(
                surf,
                law,
                solve_jenkins(g, shifted, surf.area, law, initial=case.orbit.displacement),
            )
    raise ArithmeticError(f"Full-order correction did not converge: {history}")
