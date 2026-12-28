"""八叶盘实体刚度失谐与预压离散 / Full FE ports, one event-integrated slider per joint."""

from dataclasses import dataclass
from math import tau

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare
from nhp.forces.events import closed_windows, find_crossings
from nhp.models.ndcsi4 import FRAME, ROT, assemble
from papers.disk import ALPHA, BETA, geometry
from papers.mistuning import DIRECTION, Ring, State, kernels, spatial

# Assumed E deviations in the central span. p_j and δ_j need not be correlated.
SCATTER = np.array([0, -0.02, 0.01, 0.02, -0.01, -0.015, 0.015, 0.0])
EO4 = (-1.0) ** np.arange(8)
AXES = FRAME[[2, 0]]  # axial, compression


def _span(x, cells):
    """The input has one solid set. Select the narrow blade span by cell-centroid radius."""
    radius = np.linalg.norm(x[cells].mean(axis=1)[:, :2], axis=1)
    chosen = cells[(radius > 0.025) & (radius < 0.045)]
    if len(chosen) != 60:
        raise ValueError("expected 60 H8 cells in the NDCSI4 blade span")
    nodes, ids = np.unique(chosen, return_inverse=True)
    k = assemble(x[nodes], ids.reshape(-1, 8)).K
    select = sparse.kron(sparse.eye(len(x), format="csr")[nodes], np.eye(3), format="csr")
    return select.T @ k @ select


class Structure:
    """One fixed material assignment. K_j=K+δ_j K_span, C_j=αM+βK_j in SI units."""

    def __init__(self, delta):
        self.delta = d = np.array(delta, copy=True)
        if d.shape != (8,) or d.dtype.kind not in "fiu" or not np.all(np.isfinite(d) & (d > -1)):
            raise ValueError("expected eight real finite relative E changes above -1")
        d.flags.writeable = False
        x, cells, _, self.fe, self.t0, self.t1, self.crown, weights = geometry()
        self.span = _span(x, cells)
        self.weights = weights
        eye = sparse.eye(8, format="csr")
        shift = sparse.csr_matrix(np.roll(np.eye(8), -1, axis=0))

        def ring(a, b):
            return sparse.kron(eye, a, format="csr") + sparse.kron(shift, b, format="csr")

        # Column j of shift connects sector j−1 to sector j.
        trace = ring(self.t0, self.t1)
        k = sparse.kron(eye, self.fe.K, format="csr") + sparse.kron(
            sparse.diags(d), self.span, format="csr"
        )
        self.k = trace.T @ k @ trace
        self.m = trace.T @ sparse.kron(eye, self.fe.M, format="csr") @ trace

        # Rows: relative axial motion, compression, drive (input) or axial readout (output).
        low, high = self.crown
        a, b = np.zeros((2, 3, len(x), 3))
        a[:2, high] = weights[None, :, None] * AXES[:, None, :]
        b[:2, low] = -weights[None, :, None] * (AXES @ ROT)[:, None, :]
        for side in self.crown:
            a[2, side] += weights[:, None] * [0.2, 0, 0.5]
        self.input = ring(a.reshape(3, -1), b.reshape(3, -1)) @ trace
        a[2, :, 0] = 0
        self.output = ring(a.reshape(3, -1), b.reshape(3, -1)) @ trace

    def condense(self, hz, order=3, *, ordering="MMD_ATA"):
        """One sparse factorization per harmonic, shared by all joint and blade loads."""
        if not 0 < hz < np.inf or not isinstance(order, (int, np.integer)) or order < 1:
            raise ValueError("expected positive frequency and order")
        rhs = self.input.T.toarray()
        blocks = []
        for h in range(order + 1):
            w = tau * hz * h
            z = (
                self.k
                if not h
                else (1 + 1j * BETA * w) * self.k + (1j * ALPHA * w - w * w) * self.m
            )
            blocks.append(splu(z.tocsc(), permc_spec=ordering).solve(rhs))
        kernel = np.stack([1e6 * (self.output @ a) for a in blocks]).reshape(order + 1, 8, 3, 8, 3)
        return Flexibility(self, hz, kernel, blocks)


@dataclass
class Result:
    state: State
    separation: np.ndarray
    minimum: np.ndarray
    work: np.ndarray
    work_error: float
    relative_residual: float
    absolute_residual: float
    recovery_error: float


@dataclass
class Flexibility:
    model: Structure
    hz: float
    kernel: np.ndarray
    blocks: list[np.ndarray]

    def truncate(self, order):
        """Reuse the exact linear responses at h = 0…order. Re-solve the nonlinear problem."""
        if not isinstance(order, (int, np.integer)) or not 1 <= order < len(self.blocks):
            raise ValueError("order outside the computed range")
        return Flexibility(self.model, self.hz, self.kernel[: order + 1], self.blocks[: order + 1])

    def solve(self, preload, drive=EO4, seed=None):
        state = Ring(self.kernel, drive=drive).solve(preload, seed)
        return self.verify(state, preload, np.asarray(drive))

    def verify(self, state, preload, drive=EO4):
        """Recover SI displacements and assemble the residual by sector, not via the kernel."""
        model = self.model
        fe, t0, t1 = model.fe, model.t0, model.t1
        low, high = model.crown
        weights = model.weights[:, None]
        laws = [
            Friction((0, 1), kx=0.1, ky=0.22, n0=p, mu=0.3, integration="event") for p in preload
        ]
        paired = np.stack(
            [prepare(law, q, 128).force for law, q in zip(laws, state.q, strict=True)]
        )
        force = paired[:, :, 0] - 1j * paired[:, :, 1]
        fields, jumps = [], []
        for h, block in enumerate(self.blocks):
            rhs = np.column_stack((-force[:, h], drive if h == 1 else np.zeros(8)))
            y = (block @ rhs.ravel()).reshape(8, -1).T
            u = (t0 @ y + t1 @ np.roll(y, -1, axis=1)).T.reshape(8, -1, 3)
            fields.append(u)
            jump = u[:, high] - np.roll(u[:, low], -1, axis=0) @ ROT.T
            jumps.append(1e6 * (jump * weights).sum(1) @ AXES.T)
        q = np.stack(jumps, axis=1)
        q = np.stack([q.real, -q.imag], axis=2)
        axial = 1e6 * ((fields[1][:, high, 2] + fields[1][:, low, 2]) @ weights[:, 0]) / 2
        recovery = max(np.max(abs(q - state.q)), np.max(abs(abs(axial) - state.amplitude)))
        if not recovery < 1e-8:
            raise ArithmeticError(f"recovered displacement differs by {recovery:g} µm")

        # Re-evaluate the force from recovered displacements using the PyTorch event path.
        check = np.stack(
            [law.project_fourier(torch.as_tensor(u)).numpy() for law, u in zip(laws, q)]
        )
        reaction = check[:, :, 0] - 1j * check[:, :, 1]

        def assemble_rhs(v):
            return t0.T @ v + t1.T @ np.roll(v, 1, axis=1)

        errors, rhs_norms = [], []
        damping_work, input_work = 0.0, 0.0
        for h, u in enumerate(fields):
            w = tau * self.hz * h
            a = u.reshape(8, -1).T
            elastic = fe.K @ a + (model.span @ a) * model.delta
            inertia = fe.M @ a
            damping = ALPHA * inertia + BETA * elastic
            internal = elastic - w * w * inertia + 1j * w * damping
            damping_work += 1e6 * np.pi * h * w * np.vdot(a, damping).real
            joint = reaction[:, h] @ AXES
            applied = np.zeros_like(u)
            applied[:, high] -= weights * joint[:, None, :]
            applied[:, low] += weights * (np.roll(joint, 1, axis=0) @ ROT)[:, None, :]
            if h == 1:
                imposed = weights * drive[:, None, None] * [0.2, 0, 0.5]
                for side in model.crown:
                    applied[:, side] += imposed
                    input_work += 1e6 * np.pi * np.vdot(u[:, side], imposed).imag

            rhs = assemble_rhs(applied.reshape(8, -1).T)
            errors.append(np.linalg.norm(assemble_rhs(internal) - rhs))
            rhs_norms.append(np.linalg.norm(rhs))
        relative = np.linalg.norm(errors) / np.linalg.norm(rhs_norms)
        if not relative < 1e-8:
            raise ArithmeticError(f"full ring FE residual {relative:g}")

        separation, minimum = [], []
        harmonics = np.arange(len(self.blocks))
        for coeff, p in zip(q, preload):
            trial = 0.22 * coeff[:, :, 1]
            trial[0, 0] += p
            windows, _ = closed_windows(trial)
            separation.append(1 - sum(b - a for a, b in windows) / tau)
            # Locate the minimum of the *unclipped* normal load, including grazing.
            slope = harmonics[:, None] * np.column_stack((trial[:, 1], -trial[:, 0]))
            roots = find_crossings(slope, slip_rate=True)[0] if np.any(slope) else []
            angle = harmonics[:, None] * np.r_[0.0, roots]
            minimum.append(np.min(trial[:, 0] @ np.cos(angle) + trial[:, 1] @ np.sin(angle)))
        # ∮ F_t dq_t in µJ per cycle. Normal elastic work vanishes for a closed orbit.
        work = np.pi * np.sum(
            harmonics * (check[:, :, 0, 0] * q[:, :, 1, 0] - check[:, :, 1, 0] * q[:, :, 0, 0]),
            axis=1,
        )
        work_error = abs(input_work - damping_work - work.sum()) / max(abs(input_work), 1e-12)
        if not (work_error < 1e-7 and work.min() >= -1e-9):
            raise ArithmeticError(f"work mismatch {work_error:g} or negative friction loss")
        return Result(
            state,
            np.array(separation),
            np.array(minimum),
            work,
            work_error,
            relative,
            max(errors),
            recovery,
        )


def _report(label, result):
    a = result.state.amplitude
    high = np.flatnonzero(a.max() - a <= 1e-7) + 1
    leader = "all" if len(high) == 8 else ",".join(map(str, high))
    joint = str(result.separation.argmax() + 1) if result.separation.max() > 0 else "none"
    print(
        f"{label}  A={a.max():.7f} µm @ {leader}  "
        f"open={100 * result.separation.max():.5f}% @ {joint}  "
        f"min N*={result.minimum.min() * 1000:.5f} mN  "
        f"loss={result.work.sum():.5f} µJ  FE={result.relative_residual:.3g}  "
        f"work={result.work_error:.3g}"
    )


def study():
    """Two fixed frequencies, matched 2×2 comparisons, then eight relative rotations."""
    for hz in (2700, 2800):
        order = 9 if hz == 2700 else 5
        full = [Structure(np.zeros(8)).condense(hz, 5), Structure(SCATTER).condense(hz, order)]
        waves = kernels(hz, 5, reciprocal=False)
        reference = spatial(waves)
        mismatch = np.linalg.norm(full[0].kernel - reference) / np.linalg.norm(reference)
        if not mismatch < 1e-8:
            raise ArithmeticError(f"tuned wave mismatch {mismatch:g}")
        print(f"{hz} Hz, tuned flexibility vs eight independent waves: {mismatch:.3g}")
        for mean in (0.5, 0.05):
            previous = None
            for h in (3, 5):
                states = []
                for j, model in enumerate(full):
                    sub = model.truncate(h)
                    seed = None
                    for k in (0, 1):
                        p = mean * (1 + 0.1 * k * DIRECTION)
                        result = sub.solve(p, seed=seed)
                        _report(f"p={mean} H{h} E{j} p{k}", result)
                        seed = result.state.q
                        states.append(result.state.amplitude)
                        if j == 0:
                            ref = Ring(waves[: h + 1]).solve(p)
                            np.testing.assert_allclose(states[-1], ref.amplitude, atol=1e-7, rtol=0)
                aa, ab, ba, bb = states
                print("max interaction [µm]", np.max(abs(bb - ba - ab + aa)))
                if previous is not None:
                    print("max H3→H5 change with both factors [µm]", np.max(abs(previous - bb)))
                previous = bb
        if hz == 2700:
            for h in (3, 5, 7, 9):
                offsets = range(8) if h == 5 else (1, 5)
                for shift in offsets:
                    p = 0.1 * (1 + 0.1 * np.roll(DIRECTION, shift))
                    result = full[1].truncate(h).solve(p)
                    _report(f"p=0.1 H{h} shift={shift}", result)
            p = 0.1 * (1 + 0.1 * np.roll(DIRECTION, 1))
            _report("p=0.1 H5, preload only", full[0].truncate(5).solve(p))
            _report("p=0.1 H5, E only", full[1].truncate(5).solve(np.full(8, 0.1)))


if __name__ == "__main__":
    study()
