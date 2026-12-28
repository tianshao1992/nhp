"""接触弹簧撤除后的弯曲模态 / Local residual enrichment along an opening path."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from research.mistuning import botto, botto_fe
from research.mistuning import botto_friction as bf
from research.mistuning import botto_path as bp
from research.mistuning import botto_static as bs

TARGET = 1e-9


@dataclass
class Modes:
    lam: np.ndarray
    v: np.ndarray
    residual: np.ndarray
    step: int
    columns: int

    @property
    def hz(self):
        return np.sqrt(self.lam) / (2 * np.pi)


def _residual(ku, mv, lam):
    force = ku - mv * lam
    return force, np.linalg.norm(force, axis=0) / np.linalg.norm(ku, axis=0)


class Active:
    """One independent Ritz space. Only triangular solves and mass actions are batched."""

    def __init__(self, masked, ids, root, initial, y, w):
        self.idx = ids[masked]
        self.spring = root[masked, None]
        self.V, self.KV, self.MV = initial
        self.factor = None
        if w is not None and len(self.idx):
            self.y = y[:, masked]
            self.factor = cho_factor(w[np.ix_(masked, masked)])

    def solve(self, j, anchor):
        h = self.spring * self.V[self.idx]
        mr = self.V.T @ self.MV
        kr = self.V.T @ self.KV - h.T @ h
        # V is orthogonal in the original stiffness. Solve for reciprocal eigenvalues.
        t, q = eigh(mr, kr, subset_by_index=(len(kr) - 6, len(kr) - 1))
        t, q = t[::-1], q[:, ::-1]
        if min(t) <= 0:
            raise ValueError("Check projected mass and stiffness")
        mac = (anchor.T @ self.MV @ q) ** 2 / t
        ix = mac.argmax(axis=1)
        if len(set(ix)) != len(ix) or min(mac.max(axis=1)) < 0.8:
            raise ValueError("Ambiguous mass-weighted mode assignment")
        lam = 1 / t[ix]
        p = q[:, ix] * np.sqrt(lam)
        v = self.V @ p
        ku = self.KV @ p
        ku[self.idx] -= self.spring**2 * v[self.idx]
        force, error = _residual(ku, self.MV @ p, lam)
        return Modes(lam, v, error, j, len(kr)), force

    def correct(self, z, force):
        """z starts as K⁻¹r. Remove the opened springs via Woodbury and reorthogonalize."""
        kz = force.copy()
        if self.factor is not None:
            step = cho_solve(self.factor, self.y.T @ force, check_finite=False)
            z += self.y @ step
            kz[self.idx] += self.spring * step
        for _ in range(2):
            proj = self.V.T @ kz
            z -= self.V @ proj
            kz -= self.KV @ proj
        t, q = eigh(z.T @ kz)
        if min(t) <= np.finfo(float).eps * max(t):
            raise ValueError("Dependent correction directions")
        norm = q / np.sqrt(t)
        return z @ norm, kz @ norm

    def extend(self, z, kz, mz):
        self.V = np.column_stack((self.V, z))
        self.KV = np.column_stack((self.KV, kz))
        self.MV = np.column_stack((self.MV, mz))


def _verify(K, M, indices, spring, masks, output, diagnostic=False):
    """Independently apply full matrices. Never trust a cached Ritz residual alone."""
    for masked, modes in zip(masks, output, strict=True):
        ku = K @ modes.v
        ku[indices] -= (spring * masked)[:, None] * modes.v[indices]
        _, modes.residual = _residual(ku, M @ modes.v, modes.lam)
        if not np.isfinite(modes.residual).all():
            raise ValueError("Non-finite mode residual")
        if not diagnostic and max(modes.residual) > TARGET:
            raise RuntimeError("Mode residual exceeds tolerance; increase order or run full")
    return output


def batch(K, M, indices, spring, masks, select, *, order=8, woodbury=True, diagnostic=False):
    """K is all-closed. True removes one diagonal spring. select(v) identifies targets."""
    if (
        order < 0
        or not len(masks)
        or masks.shape != (len(masks), len(indices))
        or masks.dtype != bool
    ):
        raise ValueError("Check iteration limit and boolean opening masks")
    if (
        len(np.unique(indices)) != len(indices)
        or spring.shape != indices.shape
        or not np.isfinite(spring).all()
        or np.any(spring <= 0)
    ):
        raise ValueError("Require a positive stiffness per unique jump coordinate")
    lam, phi = botto_fe.modes(K, M)
    if min(lam) <= 0:
        raise ValueError("All-closed reference must be positive definite")
    anchor = phi[:, select(phi)]
    U = phi / np.sqrt(lam)
    initial = U, K @ U, M @ U
    root = np.sqrt(spring)
    Y = W = None
    if order:
        chol = cho_factor(K)
        if woodbury:
            rhs = np.zeros((len(K), len(indices)))
            rhs[indices, np.arange(len(indices))] = root
            Y = cho_solve(chol, rhs)
            W = np.eye(len(indices)) - Y[indices] * root[:, None]
    groups = {i: Active(mask, indices, root, initial, Y, W) for i, mask in enumerate(masks)}
    output = [None] * len(masks)
    for j in range(order + 1):
        bad = {}
        for i, model in groups.items():
            output[i], r = model.solve(j, anchor)
            error = output[i].residual
            if max(error) > TARGET / 2:
                bad[i] = r[:, error > TARGET / 2]
        if not bad or j == order:
            break
        # 单一参考分解，多右端 / One solve per round for the remaining modes and masks.
        groups = {i: groups[i] for i in bad}
        idx = np.cumsum([a.shape[1] for a in bad.values()])[:-1]
        z = cho_solve(chol, np.column_stack(list(bad.values())))
        directions = [groups[i].correct(x, bad[i]) for i, x in zip(bad, np.split(z, idx, axis=1))]
        mz = M @ np.column_stack([d[0] for d in directions])
        for i, (v, kv), mv in zip(bad, directions, np.split(mz, idx, axis=1)):
            groups[i].extend(v, kv, mv)
    return _verify(K, M, indices, spring, masks, output, diagnostic)


def full(K, M, indices, spring, masks, select):
    """Independent eigensolve and shape selection for every open set."""
    output = []
    for mask in masks:
        k = K.copy()
        k[indices, indices] -= spring * mask
        lam, v = botto_fe.modes(k, M)
        ix = select(v)
        if min(lam) <= 0:
            raise ValueError("Nonpositive full spectrum")
        output.append(Modes(lam[ix], v[:, ix], np.zeros(len(ix)), 0, len(k)))
    return _verify(K, M, indices, spring, masks, output)


def problem(data, joint, base, profile, i):
    """One fixed axial load. Use measured geometry and a hypothetical transverse gap."""
    kn, kt, pull = bf.KN[i], bf.KT[i], bf.LOADS[i]
    curve = bp.relief(base.at(kn), pull, profile)
    j = int(np.flatnonzero(data["F_ax"] == pull).item())
    k, m = joint.system(j, kn, kt)
    points = np.flatnonzero(curve.opened.any(axis=0))
    indices = len(k) - 396 + (3 * points[:, None] + np.arange(3)).ravel()
    spring = np.tile([kn, kt, kt], len(points))
    masks = np.repeat(curve.opened[:, points], 3, axis=1)
    return curve, (k, m, indices, spring, masks, joint.bending)


def compare(mass, ref, trial, *, strict=False):
    """Compare both branches on the same contact intervals, reporting failed states."""
    error = np.stack([abs(a.hz - b.hz) for a, b in zip(ref, trial, strict=True)])
    mac = np.stack([np.diag(a.v.T @ mass @ b.v) ** 2 for a, b in zip(ref, trial, strict=True)])
    residual = np.stack([a.residual for a in trial])
    failures = np.count_nonzero(residual.max(axis=1) > TARGET)
    if strict and (error.max() > 1e-5 or mac.min() < 1 - 1e-7 or failures):
        raise ValueError("Check frequencies, branch pairing and full residuals")
    return error.max(axis=0), mac.min(), residual.max(), failures


def evaluate(case, check):
    k, m, idx, spring, masks, select = case
    if check:
        warm = (k, m, idx, spring, masks[[0, -1]], select)
        full(*warm)
        batch(*warm)
        times = np.empty((check, 2))
        for j in range(check):
            result = {}
            for method in (0, 1) if j % 2 == 0 else (1, 0):
                start = perf_counter()
                result[method] = (full, batch)[method](*case)
                times[j, method] = perf_counter() - start
            stats = compare(m, result[0], result[1], strict=True)
        print("Max Hz errors, min MAC, max residual, failed states", stats)
        print("Full and corrected [s]\n", times)
        for label, options in (
            ("Six modes", dict(order=0)),
            ("Frozen inverse", dict(woodbury=False)),
        ):
            trial = batch(*case, diagnostic=True, **options)
            print(label, compare(m, result[0], trial))
        modes = result[1]
    else:
        modes = batch(*case)
    print(
        "First/last Hz, max corrections, columns and residual",
        modes[0].hz,
        modes[-1].hz,
        max(r.step for r in modes),
        max(r.columns for r in modes),
        max(max(r.residual) for r in modes),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=botto.ARCHIVE)
    parser.add_argument("--check", type=int, default=0, metavar="N", help="N direct comparisons")
    parser.add_argument(
        "--all-loads", action="store_true", help="repeat for the six identified loads"
    )
    args = parser.parse_args()
    if args.check < 0:
        parser.error("--check must be non-negative")
    data = botto_fe.read(args.archive)
    joint = bf.Contact(data)
    k, ids, _ = bs.rig(joint)
    base = bs.Condensed(k, ids, bf.KN[0])
    profile = bs.crown(joint, data)
    for i in range(len(bf.LOADS) if args.all_loads else 1):
        curve, case = problem(data, joint, base, profile, i)
        print("Load N, segments", bf.LOADS[i], len(curve.opened))
        evaluate(case, args.check)


if __name__ == "__main__":
    main()
