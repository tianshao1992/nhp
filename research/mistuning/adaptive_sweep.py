"""整环自适应选频 / Physical snapshots and checks on the requested frequency grid."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from nhp.fem.snapshots import SnapshotSpace
from research.mistuning import full, reduction, rotating, rotor67


@dataclass
class FrequencySeeds:
    """位移和切向初值 / Apply the final snapshot pencil to both physical equations.

    The second column solves the projected tangent equation. It does not
    differentiate the least-squares algorithm. Both states require correction.
    """

    a: np.ndarray
    m: np.ndarray
    states: np.ndarray
    shape: tuple
    rhs_scale: float

    def __call__(self, hz):
        if not 0 <= hz < np.inf:
            raise ValueError("Expected a nonnegative frequency in Hz")
        d = self.a - (2 * np.pi * hz) ** 2 * self.m
        rhs = np.zeros(len(d), complex)
        rhs[0] = self.rhs_scale
        c = np.linalg.lstsq(d, rhs, rcond=None)[0]
        dc = np.linalg.lstsq(d, (8 * np.pi**2 * hz) * (self.m @ c), rcond=None)[0]
        pair = self.states @ np.column_stack((c, dc))
        return pair[:, 0].reshape(self.shape), pair[:, 1].reshape(self.shape)


def retain_anchors(c, r, shifts, anchors, errors, *, preserve=False):
    """Keep a verified solution if least squares degrades it, including repeated shifts."""
    for k, idx in enumerate(anchors):
        # With an output target, even a smaller load residual can degrade the tip.
        worse = (shifts == shifts[idx]) & (preserve | (r > errors[k]))
        c[:, worse] = 0
        c[k, worse] = 1
        r[worse] = errors[k]


def modal_load(vh, force):
    """Project a physical residual before QR can discard weak resonant forcing."""
    wave = np.fft.ifft(force, axis=1, norm="ortho")
    return np.einsum("jdk,dj->jk", vh, wave).ravel()


def tip_correction(load, shifts, stiffness, output):
    """Estimate C V (Vᴴ Z V)⁻¹ Vᴴ r. Modes outside V remain invisible."""
    eye = np.eye(len(stiffness))
    change = np.empty(len(shifts))
    for j, w2 in enumerate(shifts):
        correction = np.linalg.solve(stiffness - w2 * eye, load[:, j])
        change[j] = np.max(abs(output @ correction))
    if not np.isfinite(change).all():
        raise ArithmeticError("Nonfinite tip correction")
    return change


def interpolate(
    part,
    delta,
    basis,
    free,
    inverse,
    hz,
    *,
    eo,
    feedback=None,
    loss=0.01,
    limit=36,
    target=6e-7,
    tol=1e-6,
    check_all=False,
    warm=False,
    modes=None,
    weight=0.0,
    keep_seeds=False,
    tip_atol=None,
):
    """Target the largest compressed residual. Re-evaluate selected points independently."""
    hz = np.asarray(hz, float)
    if (
        hz.ndim != 1
        or not len(hz)
        or not np.isfinite(hz).all()
        or np.any(hz < 0)
        or not (0 < target <= tol < 1)
        or not 0 <= weight < np.inf
        or (tip_atol is not None and not 0 < tip_atol < np.inf)
    ):
        raise ValueError("Invalid frequencies or residual tolerances")
    w2 = (2 * np.pi * hz) ** 2
    n = len(delta)
    if modes is None:
        modes = min(4 if feedback is not None else 3, free.shape[2])
    phase = np.exp(-2j * np.pi * eo * np.arange(n) / n)
    f = part.assemble(part.force[:, None] * phase)
    space = SnapshotSpace(f.ravel(), min(limit, len(hz)))
    if weight:
        # Orthonormalize per wave before weighting low-mode forces in Euclidean norm.
        directions = np.linalg.qr(free[:, :, :modes])[0].conj()
        rows = np.empty((n * modes, space.q.shape[1]), complex)
        filled = 0
    if tip_atol is not None:
        vh = free[:, :, :modes].conj()
        modal_f = modal_load(vh, f)
        modal_a = np.empty((n * modes, space.capacity), complex)
        modal_m = np.empty_like(modal_a)
        k, _, output = basis.system(delta, eo, modes=modes)
        stiffness = (1 + 1j * loss) * k
        if feedback is not None:
            stiffness += feedback.project(part, free[:, :, :modes])
    # States support verification and starting guesses. Physical output is linear in X.
    states = np.empty((f.size, space.capacity), complex, order="F")
    tips = np.empty((n, space.capacity), complex)
    anchors = []
    errors = []
    iterations = []
    initial = None
    j = len(hz) // 2
    start = perf_counter()
    while True:
        solution = full.balance(
            part,
            basis,
            free,
            inverse,
            delta,
            eo,
            hz[j],
            loss,
            modes=modes,
            feedback=feedback,
            keep_state=True,
            tol=target,
            initial=initial,
        )
        if not solution.converged:
            raise ArithmeticError(f"Anchor {hz[j]} Hz failed: {solution.residuals}")
        x = solution.state
        ax = full.action(part, delta, loss, x, 0, feedback)
        mx = part.assemble(part.m @ part.expand(x))
        states[:, space.size] = x.ravel()
        tips[:, space.size] = solution.tips
        if tip_atol is not None:
            modal_a[:, space.size] = modal_load(vh, ax)
            modal_m[:, space.size] = modal_load(vh, mx)
        space.append(ax.ravel(), mx.ravel())
        anchors.append(j)
        errors.append(solution.residuals[-1])
        iterations.append(len(solution.residuals) - 1)
        projection = None
        if weight:
            for k in range(filled, space.rank):
                rows[:, k] = modal_load(directions, space.q[:, k].reshape(f.shape))
            filled = space.rank
            projection = weight * rows[:, :filled]
        c, r = space.fit(w2, projection=projection)
        retain_anchors(c, r, w2, anchors, errors, preserve=tip_atol is not None)
        print(
            "anchor",
            len(anchors),
            hz[j],
            solution.residuals[-1],
            "grid max",
            r.max(),
            "at",
            hz[r.argmax()],
            "elapsed",
            perf_counter() - start,
            flush=True,
        )
        j = int(r.argmax())
        if r[j] <= target:
            if tip_atol is None:
                break
            # Keep the modal check independent of the compressed residual basis.
            load = modal_f[:, None] - modal_a[:, : space.size] @ c
            load += (modal_m[:, : space.size] @ c) * w2
            change = tip_correction(load, w2, stiffness, output)
            j = int(change.argmax())
            print("estimated tip correction", change[j], "at", hz[j], flush=True)
            if change[j] <= tip_atol:
                break
            if j in anchors or space.size == space.capacity:
                raise ArithmeticError(f"Unresolved tip correction at {hz[j]} Hz: {change[j]:g}")
        if j in anchors or space.size == space.capacity:
            raise ArithmeticError(f"Unresolved grid at {hz[j]} Hz: {r[j]:g}")
        if warm:
            initial = (states[:, : space.size] @ c[:, j]).reshape(f.shape)
    y = (tips[:, : space.size] @ c).T
    largest = int(np.argmax(np.max(abs(y), axis=1)))
    points = np.unique(
        [
            0,
            len(hz) - 1,
            largest,
            np.argmax(r),
            np.argmax(np.linalg.norm(c, axis=0)),
            *np.linspace(0, len(hz) - 1, 9, dtype=int),
        ]
    )
    if check_all:
        points = np.arange(len(hz))
    direct = np.full(len(hz), np.nan)
    start = perf_counter()
    for first in range(0, len(points), 4):
        ids = points[first : first + 4]
        block = states[:, : space.size] @ c[:, ids]
        for j, col in zip(ids, block.T, strict=True):
            residual = f - full.action(part, delta, loss, col.reshape(f.shape), w2[j], feedback)
            direct[j] = np.linalg.norm(residual) / space.scale
    print(
        "true residual", len(points), "checks", direct[points].max(), "time", perf_counter() - start
    )
    if not np.all(direct[points] <= tol):
        raise ArithmeticError(
            f"Failed physical checks at {hz[points[~(direct[points] <= tol)]]} Hz"
        )
    print("Total static inverse applications", sum(iterations))
    result = dict(
        hz=hz,
        tips=y,
        estimate=r,
        residual=direct,
        anchors=np.asarray(anchors),
        iterations=np.asarray(iterations),
    )
    if tip_atol is not None:
        result["tip_correction"] = change
    if keep_seeds:
        # Drop the large QR factor. Reuse only the independent states and two small matrices.
        small = np.s_[: space.rank, : space.size]
        result["seeds"] = FrequencySeeds(
            space.a[small], space.m[small], states[:, : space.size], f.shape, space.rhs
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("scipy", "pardiso"), default="scipy")
    parser.add_argument("--band", choices=("first", "second", "heated", "mapped"), default="first")
    parser.add_argument("--check-all", action="store_true")
    parser.add_argument("--limit", type=int, default=36)
    parser.add_argument("--weight", type=float, default=0, help="Extra low-mode residual weight")
    parser.add_argument(
        "--warm", action="store_true", help="Initialize new anchors from the current fit"
    )
    parser.add_argument(
        "--tip-atol", type=float, help="Trigger refinement on modal tip correction [m]"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output filename")
    heat = args.band in ("heated", "mapped")
    start = perf_counter()
    if heat:
        part, delta, feedback = rotating.prepare(args.solver, mapped=args.band == "mapped")
        hz = np.linspace(503.76, 553.76, 501)
    else:
        part, delta = rotor67.sector()
        feedback = None
        hz = np.linspace(350, 400, 501) if args.band == "first" else np.linspace(700, 780, 401)
    basis, free = reduction.reduce(part, len(delta), solver=args.solver, steps=4 if heat else 3)
    with full.static_inverse(part, len(delta), args.solver) as solve:
        prep = perf_counter() - start
        print("prepare [s]", prep, flush=True)
        result = interpolate(
            part,
            delta,
            basis,
            free,
            solve,
            hz,
            eo=rotating.EO if heat else 2,
            feedback=feedback,
            limit=args.limit,
            check_all=args.check_all,
            warm=args.warm,
            weight=args.weight,
            tip_atol=args.tip_atol,
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            np.savez(file, **result)
    print("total [s]", perf_counter() - start)


if __name__ == "__main__":
    main()
