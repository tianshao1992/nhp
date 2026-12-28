"""双燕尾接头的两个边界 / Closed frictionless and tied limits, doi:10.17632/xkssd7gr92.1."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat
from scipy.linalg import block_diag, cho_factor, cho_solve, eigh
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, eigsh

from research.mistuning import botto


def read(path, check=False):
    with ZipFile(path) as archive:
        info = archive.getinfo("FE Reduced Models/FE_Reduced_Model.mat")
        if info.file_size != 220_141_620:
            raise ValueError("Unexpected FE model size")
        data = archive.read(info)
    if (
        sha256(data).hexdigest()
        != "514e0d0388ece31c5236204f8b73e9cad4258f4e3aa11dd2e0ed5816f27b14a0"
    ):
        raise ValueError("Unexpected FE SHA-256")
    keys = ["SlotXn", "Blade", "SlotXp", "F_ax", "CONNECTIVITY"]
    if check:
        keys += ["K_GLOB_SE", "M_GLOB"]
    return loadmat(BytesIO(data), simplify_cells=True, variable_names=keys)


def tangents(points):
    """正交切向基 / SVD of one planar 33-node face in millimetres."""
    _, s, vt = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    if s[1] < 1e-6 or s[2] > 1e-6:
        raise ValueError("Expected non-collinear coplanar nodes")
    return vt[:2].T


def _coordinates(body, dofs):
    idx = (dofs - body["NdofsPreviousBodies"]) // 3
    return body["AnsysNODES"][idx, 1:]


class Joint:
    """Both limits use the same 870 physical coordinates. Add 264 slips if released."""

    def __init__(self, data, release):
        self.left, self.blade, self.right = (data[name] for name in ("SlotXn", "Blade", "SlotXp"))
        slots = (self.left, self.right)
        n = sum(u["Ndof"] for u in (*slots, self.blade))
        fixed = np.concatenate(
            [s["NdofsPreviousBodies"] + s["Master"]["Base"]["dofs"].astype(int) - 1 for s in slots]
        )
        pairs = data["CONNECTIVITY"].astype(int) - 1
        if np.unique(pairs).size != pairs.size or np.intersect1d(pairs, fixed).size:
            raise ValueError("Check contact connectivity and supports")
        master, slave = pairs[:, :3].ravel(), pairs[:, 3:].ravel()
        free = np.setdiff1d(np.arange(n), np.r_[fixed, slave])
        T = np.zeros((n, len(free) + 2 * len(pairs) * release))
        T[free, np.arange(len(free))] = 1
        T[slave] = T[master]
        # u_slot = u_blade + [t1 t2] s. The sign of each contact normal is immaterial.
        if release:
            for j, side in enumerate((self.right, self.right, self.left, self.left)):
                face = pairs[33 * j : 33 * (j + 1)]

                points = _coordinates(self.blade, face[:, 0])
                np.testing.assert_allclose(
                    points, _coordinates(side, face[:, 3]), rtol=0, atol=1e-8
                )
                cols = len(free) + 66 * j
                T[face[:, 3:].ravel(), cols : cols + 66] = np.kron(np.eye(33), tangents(points))
        self.T = T
        # Blade DOFs are retained unchanged and contiguous in both limits.
        offset = int(np.searchsorted(free, self.blade["NdofsPreviousBodies"]))
        self.span = slice(offset, offset + self.blade["Ndof"])
        np.testing.assert_array_equal(free[self.span], self.blade["dofsGLOB"] - 1)
        self.line = []
        stations = []
        for part in ("Zp", "Zn"):
            line = self.blade["Master"]["Mid"][part]["All"]
            order = line["AnsysNODES"][:, 1].argsort()
            stations.append(line["AnsysNODES"][order, 1])
            self.line.append(offset + line["dofs"].astype(int).reshape(-1, 3)[order] - 1)
        np.testing.assert_allclose(*stations, atol=1e-8)

    def support(self):
        """只算一次支座贡献 / Project the fixed slot blocks once per joint model."""
        out = np.zeros((2, self.T.shape[1], self.T.shape[1]))
        for slot in (self.left, self.right):
            S = csr_matrix(self.T[slot["dofsGLOB"] - 1])
            for matrix, key in zip(out, ("K", "M")):
                matrix += S.T @ (slot[key] @ S)
        return out

    def assemble(self, j, support):
        k, m = support.copy()
        k[self.span, self.span] += self.blade["K"][:, :, j]
        m[self.span, self.span] += self.blade["M"][:, :, j]
        return k, m

    def dense(self, data, j):
        """Independent dense projection using the supplied complete K and paired mass."""
        mass = block_diag(self.left["M"], self.blade["M"][:, :, j], self.right["M"])
        return tuple(self.T.T @ (a @ self.T) for a in (data["K_GLOB_SE"][:, :, j], mass))

    def midline(self, v):
        top, bottom = self.line
        return (v[top] + v[bottom]) / 2

    def bending(self, v):
        return bending(self.midline(v))


def bending(line):
    """Select Z bending by polarization and internal sign changes, never by measured Hz."""
    z = line[:, 2]
    znorm = np.linalg.norm(z, axis=0)
    strong = znorm > 0.9 * np.linalg.norm(line, axis=(0, 1))
    ids = {}
    for j in np.flatnonzero(strong):
        x = z[:, j]
        signs = np.sign(x[abs(x) > 0.03 * np.max(abs(x))])
        crossings = np.count_nonzero(np.diff(signs))
        if crossings in ids:
            raise ValueError("Ambiguous bending shape")
        ids[crossings] = j
    if 0 not in ids or 1 not in ids:
        raise ValueError("Missing first or second Z bending")
    return np.array([ids[0], ids[1]])


def modes(k, m):
    """Shift below zero to allow a nearly free Y translation in the released case."""
    sigma = -((2 * np.pi * 100) ** 2)
    chol = cho_factor(k - sigma * m)
    inv = LinearOperator(
        k.shape, matvec=lambda b: cho_solve(chol, b, check_finite=False), dtype=k.dtype
    )
    return eigsh(
        k, k=6, M=m, sigma=sigma, OPinv=inv, v0=np.random.default_rng(0).normal(size=len(k))
    )


def residual(k, m, lam, v):
    kv = k @ v
    return np.max(np.linalg.norm(kv - (m @ v) * lam, axis=0) / np.linalg.norm(kv, axis=0))


def scan(data, release, check=0):
    """Collect frequencies on the 16 FE load values without interpolating modal coordinates."""
    joint = Joint(data, release)
    times = np.zeros((check, 2))
    count = len(data["F_ax"])
    hz = []
    worst = 0.0
    if check:
        # One warm-up at the first load for each projection.
        joint.dense(data, 0)
        joint.assemble(0, joint.support())
        mass0 = joint.T.T @ (data["M_GLOB"] @ joint.T)
    else:
        support = joint.support()
    delta = mass_effect = dense_res = 0.0
    for j in range(count):
        if check:
            for repeat in range(check):
                for method in (0, 1) if repeat % 2 == 0 else (1, 0):
                    start = perf_counter()
                    if method:
                        if j == 0:
                            support = joint.support()
                        k, m = joint.assemble(j, support)
                    else:
                        kd, md = joint.dense(data, j)
                    times[repeat, method] += perf_counter() - start
                np.testing.assert_allclose(k, kd, rtol=2e-13, atol=1e-9)
                np.testing.assert_allclose(m, md, rtol=2e-13, atol=1e-15)
        else:
            k, m = joint.assemble(j, support)
        lam, v = modes(k, m)
        ids = joint.bending(v)
        if not np.all(lam > 0) or np.any(ids != np.array([0, 2]) + int(release)):
            raise ValueError("Review the bending branches at this load")
        if release:
            first = joint.midline(v[:, 0])
            y = first[:, 1]
            if np.linalg.norm(y) < 0.99 * np.linalg.norm(first) or np.ptp(y) > 1e-5 * np.max(
                abs(y)
            ):
                raise ValueError("Check the near-free Y mode")
        freq = np.sqrt(lam) / (2 * np.pi)
        hz.append([*freq[ids], freq[1], freq[0]])
        worst = max(worst, residual(k, m, lam[ids], v[:, ids]))
        if check:
            ref, q = eigh(kd, md, subset_by_index=(0, 5))
            ix = joint.bending(q)
            dense_res = max(dense_res, residual(kd, md, ref[ix], q[:, ix]))
            mac = np.diag(v[:, ids].T @ m @ q[:, ix]) ** 2
            if min(mac) < 1 - 1e-7:
                raise ValueError("Dense and iterative modes disagree")
            delta = max(delta, max(abs(freq[ids] - np.sqrt(ref[ix]) / (2 * np.pi))))
            frozen, u = modes(k, mass0)
            mass_effect = max(
                mass_effect, max(abs(freq[ids] - np.sqrt(frozen[joint.bending(u)]) / (2 * np.pi)))
            )
    if worst > 1e-9 or delta > 1e-4 or dense_res > 1e-6:
        raise ValueError("Inspect modal residuals and frequencies")
    print("Released, DOFs, max bending residual", release, joint.T.shape[1], worst)
    if check:
        print(
            "Dense residual, max Hz differences vs dense and fixed M", dense_res, delta, mass_effect
        )
        print("Projection only [s], dense and cached\n", times)
    return np.array(hz)


def compare(loads, tied, released, observations):
    """Identify limits by mode first, interpolate frequency only. No load extrapolation."""
    p, f = observations.T
    if (
        not all(np.isfinite(x).all() for x in (loads, tied, released, observations))
        or np.any(np.diff(loads) <= 0)
        or np.any(p < loads[0])
        or np.any(p > loads[-1])
        or np.any(tied <= released)
    ):
        raise ValueError("Check axial load range and modal pairing")
    high, low = (np.interp(p, loads, x) for x in (tied, released))
    ratio = (f * f - low * low) / (high * high - low * low)
    return high, low, ratio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=botto.ARCHIVE)
    parser.add_argument(
        "--check",
        type=int,
        metavar="N",
        default=0,
        help="check dense projection and repeat projection timing N times",
    )
    args = parser.parse_args()
    if args.check < 0:
        parser.error("--check must be non-negative")
    data = read(args.archive, args.check)
    loads = data["F_ax"].astype(float)
    tied, released = (scan(data, slide, args.check) for slide in (False, True))
    del data
    print("Load [N], tied and released Z1, Z2, low released mode [Hz]")
    print(np.column_stack((loads, tied[:, :2], released[:, :2], released[:, 3])).round(3))
    # Every second interior load is withheld from the interpolation check.
    probe = np.arange(1, len(loads) - 1, 2)
    for table in (tied, released):
        miss = [
            np.max(abs(f[probe] - np.interp(loads[probe], loads[::2], f[::2])))
            for f in table[:, :2].T
        ]
        print("Withheld FE loads, max interpolation errors [Hz]", np.round(miss, 5))
    rec = {1: [], 2: []}
    for r in botto.trials(args.archive):
        mid = r.time / r.time[-1]
        f = np.median(r.reference[(mid >= 0.2) & (mid <= 0.8), 0])
        rec[r.mode].append((r.load, f))
    spread = []
    for j, rows in enumerate(rec.values()):
        p, f = np.array(rows).T
        hi, lo, g = compare(loads, tied[:, j], released[:, j], np.array(rows))

        def rms(x):
            return np.sqrt(np.mean(x**2))

        print(
            "Mode, records, between, RMS Hz tied/released",
            j + 1,
            len(p),
            sum((g > 0) & (g < 1)),
            rms(hi - f),
            rms(lo - f),
        )
        if j == 1:
            print("Wrong second ordinal RMS Hz", rms(np.interp(p, loads, tied[:, 2]) - f))
        print("Load, count, released, min/max test, tied [Hz], min/max ratio")
        bounds = {}
        for load in sorted(set(p)):
            ids = p == load
            bounds[load] = (min(g[ids]), max(g[ids]))
            print(
                load,
                ids.sum(),
                np.round([lo[ids][0], min(f[ids]), max(f[ids]), hi[ids][0], *bounds[load]], 3),
            )
        spread.append(bounds)
    a, b = spread
    common = a.keys() & b.keys()
    print(
        "Shared loads and disjoint ratio ranges",
        len(common),
        sum(max(a[p][0], b[p][0]) > min(a[p][1], b[p][1]) for p in common),
    )


if __name__ == "__main__":
    main()
