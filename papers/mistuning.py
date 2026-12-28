"""整盘预压离散 / EO4, eight compliant joints. Blade matrices remain identical."""

from dataclasses import dataclass
from functools import lru_cache
from math import tau

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import root
from scipy.sparse.linalg import splu

from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare
from nhp.models.ndcsi4 import PITCH, shroud_map
from papers.disk import ALPHA, BETA, geometry, modes

# 接头 j 跨叶片 j 与 j+1 / p_j = p0 (1 + s d_j / 100), s in percentage points.
DIRECTION = np.array([1.0, -0.4, 0.6, -1.0, 0.2, -0.8, 0.5, -0.1])


def _direct(hz, order):
    """原八个节径独立分解 / Reference with separate load and observation rows."""
    x, _, _, _, t0, t1, crown, weights = geometry()
    axial = np.zeros_like(x)
    for side in crown:
        axial[side, 2] = weights / 2
    out = np.empty((order + 1, 8, 3, 3), complex)
    for nd in range(8):
        m = modes(nd)
        t = t0 + np.exp(-1j * nd * PITCH) * t1
        observe = np.vstack([m.ports[:2], axial.ravel() @ t])
        # 全阶复动刚度 / Use the original sparse matrices, not the retained modes.
        for h in range(order + 1):
            w = tau * hz * h
            z = (1 + 1j * BETA * w) * m.stiffness + (1j * ALPHA * w - w * w) * m.mass
            out[h, nd] = 1e6 * observe @ splu(z.tocsc()).solve(m.ports.conj().T)
    return out


def _transfer(mass, stiffness, ports, w):
    """Joint, drive and measurement ports in µm/N. No modal truncation."""
    z = (1 + 1j * BETA * w) * stiffness + (1j * ALPHA * w - w * w) * mass
    return 1e6 * ports @ splu(z.tocsc()).solve(ports.conj().T)


@lru_cache(maxsize=1)
def _sectors():
    """固定网格、静止结构 / Assemble the five independent waves and their DC blocks once."""
    x, _, _, fe, t0, t1, crown, weights = geometry(backend="skfem", device=None, split=1)
    load, axial = np.zeros_like(x), np.zeros_like(x)
    for side in crown:
        load[side] += weights[:, None] * [0.2, 0, 0.5]
        axial[side, 2] = weights / 2
    sectors = []
    for nd in range(5):
        phase = nd * PITCH
        t = t0 + np.exp(-1j * phase) * t1
        jump = np.kron(weights, np.eye(3)) @ shroud_map(len(x), crown, phase)
        # Include the observation as a fourth load so reciprocity swaps both port sets.
        ports = np.vstack([jump[[2, 0]], load.ravel(), axial.ravel()]) @ t
        if nd in (0, 4):
            t, ports = t.real, ports.real
        mass, stiffness = (t.conj().T @ a @ t for a in (fe.M, fe.K))
        dc = _transfer(mass, stiffness, ports, 0)
        sectors.append((mass, stiffness, ports, dc))
    return sectors


def kernels(hz, order=3, *, reciprocal=True):
    """Rows [axial jump, compression, axial motion], columns [axial pair, normal pair, drive].

    The tuned structure is reciprocal. Its eight joint preloads can still be unequal.
    Set reciprocal=False to factor all eight nodal diameters independently.
    """
    if not 0 < hz < np.inf or not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("expected positive frequency and harmonic order")
    if not reciprocal:
        return _direct(hz, order)
    out = np.empty((order + 1, 8, 3, 3), complex)
    for nd, (mass, stiffness, ports, dc) in enumerate(_sectors()):
        for h in range(order + 1):
            g = dc if h == 0 else _transfer(mass, stiffness, ports, tau * hz * h)
            out[h, nd] = g[[0, 1, 3], :3]
            if nd not in (0, 4):
                # 有阻尼时是转置 / Z_{8−nd}(ω) = Z_nd(ω)ᵀ, not its conjugate transpose.
                out[h, 8 - nd] = g.T[[0, 1, 3], :3]
    return out


def spatial(kernel):
    """扇区 j 的行波 / exp(-i n j π/4) gives G_h = U diag(G_hn) U*."""
    u = np.fft.fft(np.eye(8), norm="ortho")
    return np.einsum("jn,hnab,kn->hjakb", u, kernel, u.conj())


@dataclass
class State:
    q: np.ndarray
    amplitude: np.ndarray
    sensitivity: np.ndarray
    residual: float


class Ring:
    """q + G F(q,p) = q₀. Use one axial Jenkins slider and one normal per joint."""

    def __init__(self, kernel, *, single=False, drive=None):
        """Accept wave blocks or physical [h, joint, row, joint, column] blocks."""
        nh = len(kernel)
        if kernel.ndim == 5:
            if single or kernel.shape[1:] != (8, 3, 8, 3):
                raise ValueError("physical flexibility requires the full eight-joint ring")
            a = kernel
        elif single:
            # EO4 tuned control. Mean and even time harmonics use spatial order 0.
            a = kernel[np.arange(nh), 4 * (np.arange(nh) % 2)][:, None, :, None, :]
        else:
            a = spatial(kernel)
        n = a.shape[1]
        self.shape = (n, nh, 2, 2)
        # q[joint, harmonic, cos/sin, axial/normal] with the zero DC sine slot.
        g = np.zeros(self.shape * 2)
        for h, term in enumerate(a):
            m = term[:, :2, :, :2]
            g[:, h, 0, :, :, h, 0, :] = m.real
            if h:
                g[:, h, 0, :, :, h, 1, :] = m.imag
                g[:, h, 1, :, :, h, 0, :] = -m.imag
                g[:, h, 1, :, :, h, 1, :] = m.real
        self.g = g.reshape(4 * n * nh, -1)
        drive = (-1.0) ** np.arange(n) if drive is None else np.asarray(drive)
        if drive.shape != (n,) or drive.dtype.kind not in "iufc" or not np.isfinite(drive).all():
            raise ValueError("expected one complex excitation amplitude per sector")
        forced = a[1, :, :, :, 2] @ drive
        q0 = np.zeros(self.shape)
        q0[:, 1, 0, :], q0[:, 1, 1, :] = forced[:, :2].real, -forced[:, :2].imag
        self.q0 = q0.ravel()
        self.y0 = forced[:, 2]
        self.output = a[1, :, 2, :, :2].reshape(n, -1)

    def solve(self, loads, seed=None):
        n, nh, _, _ = self.shape
        p = np.asarray(loads)
        if p.shape != (n,) or not np.all(np.isfinite(p) & (p > 0)):
            raise ValueError("one positive preload per joint")
        laws = [
            Friction((0, 1), kx=0.1, ky=0.22, n0=load, mu=0.3, integration="event") for load in p
        ]

        def equations(q):
            f, k, _ = contact_blocks(laws, q.reshape(self.shape))
            return q - self.q0 + self.g @ f, np.eye(len(q)) + self.g @ k

        x0 = self.q0 if seed is None else np.asarray(seed).reshape(self.q0.shape)
        q = root(equations, x0, jac=True, tol=1e-11).x
        f, k, fp = contact_blocks(laws, q.reshape(self.shape))
        error = np.max(abs(q - self.q0 + self.g @ f))
        if not error < 1e-9:
            raise ArithmeticError(f"Residual {error}")
        # 全部八列共用同一切线 / Solve all preload derivatives with the same Jacobian.
        dq = np.linalg.solve(np.eye(len(q)) + self.g @ k, -self.g @ fp)

        def observe(values):
            a = values.reshape(*self.shape, -1)[:, 1]
            return self.output @ (a[:, 0] - 1j * a[:, 1]).reshape(2 * n, -1)

        y = self.y0 - observe(f)[:, 0]
        dy = -observe(k @ dq + fp)
        a = abs(y)
        if np.any(a == 0):
            raise ArithmeticError("axial amplitude derivative undefined at zero")
        da = (y[:, None].conj() * dy).real / a[:, None]
        return State(q.reshape(self.shape), a, da, error)


def contact_blocks(laws, q, *, stacked=False):
    """共享接触切线 / Joint forces and their displacement and preload derivatives."""
    width = 4 * q.shape[1]
    local = [prepare(law, coeff, 128) for law, coeff in zip(laws, q, strict=True)]
    f = np.stack([part.force for part in local]).ravel()
    k = [part.jacobian[:, :width] for part in local]
    fp = [part.jacobian[:, width + part.parameters.index("n0"), None] for part in local]
    if stacked:
        return f, np.stack(k), np.stack(fp)
    return f, block_diag(*k), block_diag(*fp)


def compare(hz, mean=0.5, *, reciprocal=True):
    """逐叶对比 / Fixed-frequency ratios, with an independent tuned sector solve."""
    kernel = kernels(hz, reciprocal=reciprocal)
    single = Ring(kernel, single=True).solve([mean])
    ring = Ring(kernel)
    p = np.full(8, mean, dtype=float)
    tuned = ring.solve(p)
    # EO4: advancing one blade shifts time phase by π, including its harmonics.
    signs = (-1.0) ** np.outer(np.arange(8), np.arange(len(kernel)))
    mismatch = np.max(abs(tuned.q - signs[:, :, None, None] * single.q))
    if mismatch > 1e-8 or np.max(abs(tuned.amplitude - single.amplitude)) > 1e-8:
        raise ArithmeticError("tuned full ring and sector disagree")
    dp = mean * DIRECTION / 100
    changed = ring.solve(p + 10 * dp, tuned.q)
    derivative = tuned.sensitivity @ dp
    step = 0.01
    upper = ring.solve(p + step * dp, tuned.q)
    lower = ring.solve(p - step * dp, tuned.q)
    fd = (upper.amplitude - lower.amplitude) / (2 * step)
    if np.max(abs(derivative - fd)) > 1e-8:
        raise ArithmeticError("directional derivative differs from re-solved responses")

    responses, slopes = [], []
    for j in range(8):
        base = dict(frequency_Hz=hz, blade=j + 1, mean_N=mean, direction=DIRECTION[j])
        responses.append(
            dict(
                **base,
                preload_N=p[j] + 10 * dp[j],
                single_um=single.amplitude[0],
                tuned_um=tuned.amplitude[j],
                scattered_um=changed.amplitude[j],
                ratio=changed.amplitude[j] / tuned.amplitude[j],
                sector_error_um=mismatch,
                residual_um=changed.residual,
            )
        )
        slopes.append(
            dict(
                **base,
                step_pp=step,
                dA_ds_um_per_pp=derivative[j],
                fd_um_per_pp=fd[j],
                abs_error_um_per_pp=abs(fd[j] - derivative[j]),
                **{f"dA_dp{i + 1}_um_per_N": v for i, v in enumerate(tuned.sensitivity[j])},
            )
        )
    return responses, slopes
