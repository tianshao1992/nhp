"""八叶盘调谐行波 / Condense the H8 sector to one area-averaged shroud joint.

The HB coordinates are relative axial and compressive displacements in µm.
Frequencies passed to nhp are angular (rad/s). Loads and tractions here are in N.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from math import tau

import numpy as np
import torch
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from nhp import HarmonicBalance, HBConfig
from nhp.fem import pardiso_sequence
from nhp.forces import Friction
from nhp.models.ndcsi4 import PITCH, shroud_map

from .geometry import sector

# Rayleigh damping: ζ = 0.003 at the first two open-shroud EO4 frequencies.
FREQUENCIES = np.array([2696.62371606, 2989.71580790])
BETA = 2 * 0.003 / (tau * FREQUENCIES.sum())
ALPHA = BETA * tau**2 * FREQUENCIES.prod()


@dataclass
class Modes:
    """保留接头与外载的柔度 / Ports [t, n, external load pattern]."""

    mass: object
    stiffness: object
    ports: np.ndarray
    values: np.ndarray
    shapes: np.ndarray
    static: np.ndarray

    def dynamic(self, omega):
        """Dynamic stiffness for the physical angular frequency of one harmonic."""
        z = (1 + 1j * BETA * omega) * self.stiffness
        return z + (1j * ALPHA * omega - omega**2) * self.mass

    def direct(self, omega):
        """Untruncated sparse reference in µm/N."""
        with factor(self.dynamic(omega)) as solve:
            return 1e6 * self.ports @ solve(self.ports.conj().T)


@contextmanager
def factor(matrix, solver="scipy"):
    """Reuse one sparse factor for all loads. Real stiffness must be SPD for PARDISO."""
    if solver == "pardiso":
        with pardiso_sequence(matrix.tocsr(), threads=1) as solve:
            yield solve
    elif solver == "scipy":
        yield splu(matrix.tocsc()).solve
    else:
        raise ValueError("solver must be scipy or pardiso")


@lru_cache(maxsize=3, typed=True)
def geometry(*, backend="skfem", device=None, split=1):
    return sector(backend=backend, device=device, split=split)


@lru_cache(maxsize=24, typed=True)
def modes(nd, *, backend="skfem", device=None, split=1, solver="scipy"):
    """Harmonic h uses nd = (h EO) mod 8, including nd = 0 for the mean."""
    x, _, _, fe, t0, t1, crown, weights = geometry(backend=backend, device=device, split=split)
    phase = nd * PITCH
    t = t0 + np.exp(-1j * phase) * t1
    jump = np.kron(weights, np.eye(3)) @ shroud_map(len(x), crown, phase)
    # 两个叶冠面各一半 / The force is distributed over both faces of one sector.
    load = np.zeros_like(x)
    for side in crown:
        load[side] += weights[:, None] * [0.2, 0, 0.5]
    ports = np.vstack((jump[[2, 0]], load.ravel())) @ t
    if nd in (0, 4):
        t, ports = t.real, ports.real
    m, k = (t.conj().T @ a @ t for a in (fe.M, fe.K))
    with factor(k, solver) as solve:
        inverse = LinearOperator(k.shape, matvec=solve, dtype=k.dtype)
        lam, v = eigsh(
            k,
            M=m,
            k=48,
            sigma=0,
            OPinv=inverse,
            v0=np.random.default_rng(10).normal(size=k.shape[0]),
        )
        static = 1e6 * ports @ solve(ports.conj().T)
    order = np.argsort(lam)
    return Modes(m, k, ports, lam[order], ports @ v[:, order], static)


class Joint:
    """凝聚方程 / G⁻¹ d + F(d) = G⁻¹ g for each harmonic, with g the open response."""

    Nf = 2
    device = torch.device("cpu")

    def __init__(
        self,
        harmonics,
        eo,
        count,
        drive,
        corrected=True,
        *,
        backend="skfem",
        device=None,
        split=1,
        solver="scipy",
    ):
        if not 1 <= count <= 48 or harmonics < 1:
            raise ValueError("require 1..48 modes and a positive harmonic order")
        self.eo = eo
        self.h = np.arange(harmonics + 1)
        # 回代时沿用本次装配 / Keep the same FE matrices for independent work recovery.
        self.sectors = [
            modes(h * eo % 8, backend=backend, device=device, split=split, solver=solver)
            for h in self.h
        ]
        self.lam = np.array([m.values[:count] for m in self.sectors])
        self.damping = ALPHA + BETA * self.lam
        v = np.array([m.shapes[:, :count] for m in self.sectors])
        self.products = 1e6 * np.einsum("him,hjm->hijm", v[:, :2], v.conj())
        self.offset = np.zeros_like(self.products[..., 0])
        if corrected:
            # 低频参考柔度修正 / Recover the exact static compliance of discarded modes.
            self.offset = np.array([m.static[:2] for m in self.sectors]) - self._sum(1 / self.lam)
        self.drive = drive

    def harmonics(self, nh):
        if nh != len(self.h):
            raise ValueError("build a fresh joint for the selected harmonic order")
        return self

    def _sum(self, values):
        return np.einsum("hijm,hm->hij", self.products, values)

    def transfer(self, omega):
        """Modal flexibility, followed by two exact angular frequency derivatives."""
        h = self.h[:, None]
        s = h * omega
        inv = 1 / (self.lam - s**2 + 1j * s * self.damping)
        slope = h * (2 * s - 1j * self.damping) * inv
        return (
            self.offset + self._sum(inv),
            self._sum(inv * slope),
            self._sum(2 * inv * (slope**2 + h**2 * inv)),
        )

    @lru_cache(maxsize=4)
    def _blocks(self, omega):
        # G A = I, G b = g. Differentiate each product twice before converting to real pairs.
        g, dg, d2g = self.transfer(omega)
        if np.any(np.linalg.matrix_rank(g[:, :, :2]) < 2):
            raise ValueError("rank-deficient joint flexibility, add modes or static correction")
        a = np.linalg.inv(g[:, :, :2])
        da = -a @ dg[:, :, :2] @ a
        d2a = -a @ (d2g[:, :, :2] @ a + 2 * dg[:, :, :2] @ da)
        b = a[1] @ g[1, :, 2]
        db = da[1] @ g[1, :, 2] + a[1] @ dg[1, :, 2]
        d2b = d2a[1] @ g[1, :, 2] + 2 * da[1] @ dg[1, :, 2] + a[1] @ d2g[1, :, 2]
        size = len(self.h) * 4
        matrices = np.zeros((3, size, size))
        forces = np.zeros((3, size))
        for j, (matrix, load) in enumerate(zip((a, da, d2a), (b, db, d2b))):
            for i, block in enumerate(matrix):
                slot = slice(4 * i, 4 * i + 4)
                matrices[j, slot, slot] = np.block(
                    [[block.real, block.imag], [-block.imag, block.real]]
                )
            forces[j, 4:8] = self.drive * np.r_[load.real, -load.imag]
        matrices[:, 2:4, 2:4] = 0
        matrices[0, 2:4, 2:4] = np.eye(2)
        return torch.from_numpy(matrices[:, None]), torch.from_numpy(forces[:, None])

    def get_A(self, w):
        return self._blocks(w.item())[0][0]

    def get_DADw(self, w):
        return self._blocks(w.item())[0][1]

    def get_D2ADw2(self, w):
        return self._blocks(w.item())[0][2]

    def get_f(self, w):
        return self._blocks(w.item())[1][0]

    def get_dfdw(self, w):
        return self._blocks(w.item())[1][1]

    def get_d2fdw2(self, w):
        return self._blocks(w.item())[1][2]


def problem(
    p=0.5,
    *,
    mu=0.30,
    kt=0.10,
    kn=0.22,
    drive=1.0,
    eo=4,
    h=3,
    count=24,
    corrected=True,
    derivatives="analytic",
    backend="skfem",
    device=None,
    split=1,
    solver="scipy",
):
    """p>0 is the static normal force. p<0 sets a clearance of −p/kn µm.

    仅选择 H8 装配设备 / The modal reduction and HB solve remain on CPU.
    """
    joint = Joint(
        h, eo, count, drive, corrected, backend=backend, device=device, split=split, solver=solver
    )
    fn = Friction((0, 1), kx=kt, ky=kn, n0=p, mu=mu, integration="event")
    return HarmonicBalance(joint, joint, fn, HBConfig(h, 128, derivatives))
