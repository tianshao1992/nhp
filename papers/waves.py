"""八叶盘全阶行波柔度 / H8 point-pair strain and collocated crown motion for the 2009 studies."""

from functools import lru_cache
from math import tau

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.models.ndcsi4 import PITCH
from papers.disk import ALPHA, BETA, geometry
from papers.mistuning import DIRECTION

BLADES = np.arange(8)
# 列 n 表示 exp(-i n j π/4) / A positive order advances towards increasing blade j.
WAVES = np.fft.fft(np.eye(8), norm="ortho")
SHIFT = np.roll(np.eye(8), -1, axis=0)


@lru_cache(maxsize=1)
def ports():
    """载荷与标距 / Area-weighted drive and top-face axial extension along the blade radius."""
    x, _, _, _, _, _, crown, weights = geometry()
    load = np.zeros_like(x)
    for side in crown:
        load[side] += weights[:, None] * [0, 0, 0.5]
    # Choose the centre-line nodes nearest 27 and 33 mm on the upper surface.
    target = np.array([[0, 27, 5], [0, 33, 5]]) * 1e-3
    pair = np.linalg.norm(x[None] - target[:, None], axis=2).argmin(axis=1)
    line = x[pair[1]] - x[pair[0]]
    gauge = np.zeros_like(x)
    gauge[pair] = np.array([[-1], [1]]) * line / (line @ line)
    return np.stack((load.ravel(), gauge.ravel()))


@lru_cache(maxsize=8)
def sector(order):
    """只用循环对称性消元 / No modal truncation."""
    _, _, _, fe, t0, t1, _, _ = geometry()
    t = t0 + np.exp(-1j * order * PITCH) * t1
    return t.conj().T @ fe.K @ t, t.conj().T @ fe.M @ t, ports() @ t


def transfer(hz, order):
    """单位力的复位移和应变 / µm/N and microstrain/N, for one spatial wave."""
    k, m, b = sector(order)
    w = tau * hz
    z = (1 + 1j * BETA * w) * k + (1j * ALPHA * w - w**2) * m
    u = splu(z.tocsc()).solve(b[0].conj())
    return 1e6 * (b @ u)


def ring(hz):
    """高阶和低阶行波一起参与失谐响应 / Reassemble all eight orders in blade coordinates."""
    g = np.array([transfer(hz, n) for n in BLADES])
    return (WAVES * g.T[:, None, :]) @ WAVES.conj().T


def impedance(hz, scatter, aero):
    """附加质量与相邻叶片滞后 / Synthetic mass and aerodynamic impedances in N/µm."""
    if not 0 < hz < np.inf or not 0 <= scatter <= 1:
        raise ValueError("positive frequency and scatter in [0, 1] required")
    w = tau * hz
    mass = 0.14e-3 * (1 + scatter * DIRECTION)
    z = -(w**2) * np.diag(mass)
    if aero:
        z = z + 1j * w * 1.1 * (np.eye(8) - 0.55 * SHIFT) / (1 + 30e-6j * w)
    return 1e-6 * z


def response(g, hz, eo, scatter=0.75, aero=True):
    """联立附加力平衡 / Solve f + Z q = d with q = G f. Return motion and strain."""
    z = impedance(hz, scatter, aero)
    d = np.exp(-1j * eo * PITCH * BLADES)
    force = np.linalg.solve(np.eye(8) + z @ g[0], d)
    q, strain = g @ force
    if not max(abs(force + z @ q - d)) < 1e-10:
        raise ArithmeticError("crown force residual exceeds 1e-10 N")
    return q, strain


def direct(hz, eo, scatter=0.75, aero=True):
    """直接组装整环 / Independent check in SI units, without wave decomposition."""
    _, _, _, fe, t0, t1, _, _ = geometry()
    eye = sparse.eye(8, format="csr")
    t = sparse.kron(eye, t0) + sparse.kron(SHIFT, t1)
    w = tau * hz
    block = (1 + 1j * BETA * w) * fe.K + (1j * ALPHA * w - w**2) * fe.M
    z = t.T @ sparse.kron(eye, block, format="csr") @ t
    b, gauge = (sparse.kron(eye, row, format="csr") @ t for row in ports())
    z = z + b.T @ sparse.csr_matrix(1e6 * impedance(hz, scatter, aero)) @ b
    load = b.T @ np.exp(-1j * eo * PITCH * BLADES)
    u = splu(z.tocsc()).solve(load)
    if not np.linalg.norm(z @ u - load) < 1e-7:
        raise ArithmeticError("full-ring balance failed")
    return 1e6 * (b @ u), 1e6 * (gauge @ u)
