"""固定频率交叉检查 / A small independent DLFT check specific to TurboTopo.

Source of the discrete law: pyHarm, DLFT3D, DLFTUniGap and DLFTFriction
(Safran, Apache-2.0). Only g = 0, disjoint pairs, one fundamental and optional DC.
"""

import numpy as np
from scipy.linalg import solve


def interface_map(z, load, b):
    """给定 Bx，解结构位移与反力 / [Z Bᵀ; B 0] [x; λ] = [f; Bx]."""
    m, n = b.shape
    system = np.block([[z, b.T], [b, np.zeros((m, m))]])
    rhs = np.zeros((n + m, 1 + m))
    rhs[:n, 0] = load
    rhs[n:, 1:] = np.eye(m)
    response = solve(system, rhs)
    return response[:n], response[n:]


class DLFT:
    """q = εBx. Solve only for relative motion, then check full equilibrium."""

    def __init__(self, fe, b, tip, case, *, dc=True, passes=3):
        if not isinstance(passes, int) or passes < 1:
            raise ValueError("passes must be a positive integer")
        self.passes = passes
        self.k, self.c, self.m = (a.toarray() for a in (fe.K, fe.C, fe.M))
        self.b, self.tip = b, tip
        self.f = np.zeros(len(self.m))
        self.f[tip] = case["connectors"]["Forcing"]["amp"]
        links = [v for v in case["connectors"].values() if v["type"] == "DLFT3D"]
        (params,) = {(p["mu"], p["N0"], p["eps"], p["g"]) for p in links}
        self.mu, self.n0, self.eps, gap = params
        if gap != 0:
            raise ValueError("Only the published zero-gap case is supported")
        self.static = interface_map(self.k, 0, b) if dc else None
        nt = case["system"]["nti"]
        phase = 2 * np.pi * np.arange(nt) / nt
        self.basis = np.array([np.ones(nt), np.cos(phase), np.sin(phase)])[0 if dc else 1 :]
        self.project = self.basis.T / (self.basis**2).sum(axis=1)

    def correction(self, trial):
        """参考算法默认循环三周期。Two tangents share one Coulomb disk."""
        history = trial.reshape(-1, 3, len(self.basis)) @ self.basis
        normal, shear = history[:, 0], history[:, 1:]
        out = np.zeros_like(history)
        out[:, 0] = np.where(normal >= self.n0, normal, 0.0)
        radius = self.mu * np.abs(self.n0 - normal + out[:, 0])
        memory = np.zeros_like(shear[:, :, 0])
        nt = normal.shape[-1]
        # First predictor uses the final phase, as in pyHarm's discrete DLFT law.
        slide = np.linalg.norm(shear[:, :, -1], axis=1) >= radius[:, -1]
        for step in range(self.passes * nt):
            t = step % nt
            predictor = shear[:, :, t] - memory
            length = np.hypot(predictor[:, 0], predictor[:, 1])
            if step:
                slide = length >= radius[:, t]
            scale = np.where(slide, 1 - radius[:, t] / np.maximum(length, 1e-30), 0)
            memory += predictor * scale[:, None]
            out[:, 1:, t] = memory
        return (out @ self.project).reshape(trial.shape)

    def solve(self, omega, initial=None):
        """定频 Newton / Approximate each local Jacobian in parallel across contacts."""
        z = self.k - omega**2 * self.m + 1j * omega * self.c
        u, reaction = interface_map(z, self.f, self.b)
        m, h = len(self.b), len(self.basis)
        # Trial multiplier y = λ + q = y0 + Tq. Complex phasor = cosine - i sine.
        y0 = np.zeros((m, h))
        y0[:, -2], y0[:, -1] = reaction[:, 0].real, -reaction[:, 0].imag
        jac = np.eye(m * h).reshape(m, h, m, h)
        slope = reaction[:, 1:] / self.eps
        jac[:, -2, :, -2] += slope.real
        jac[:, -1, :, -1] += slope.real
        jac[:, -2, :, -1] += slope.imag
        jac[:, -1, :, -2] -= slope.imag
        if self.static:
            jac[:, 0, :, 0] += self.static[1][:, 1:] / self.eps
        jac = jac.reshape(m * h, -1)

        q = np.zeros(m * h) if initial is None else initial.copy()
        local = 3 * h
        delta = np.vstack([np.zeros(local), 1e-5 * np.eye(local)])
        for _ in range(30):
            trial = y0.ravel() + jac @ q
            values = self.correction(trial.reshape(-1, 1, local) + delta)
            residual = values[:, 0].ravel() - q
            if np.linalg.norm(residual) < 1e-8:
                break
            deriv = (values[:, 1:] - values[:, :1]).transpose(0, 2, 1) / 1e-5
            tangent = (deriv @ jac.reshape(-1, local, m * h)).reshape(m * h, -1)
            q += solve(np.eye(m * h) - tangent, residual)
        else:
            raise RuntimeError(f"Newton did not converge at {omega} rad/s")

        # 回代到 268 维原结构 / Re-evaluate the force from the reconstructed displacement.
        amp = q.reshape(m, h) / self.eps
        x = u[:, 0] + u[:, 1:] @ (amp[:, -2] - 1j * amp[:, -1])
        r = z @ x - self.f
        motion = np.zeros((len(x), h))
        motion[:, -2], motion[:, -1] = x.real, -x.imag
        linear = np.zeros_like(motion)
        linear[:, -2], linear[:, -1] = r.real, -r.imag
        if self.static:
            motion[:, 0] = self.static[0][:, 1:] @ amp[:, 0]
            linear[:, 0] = self.k @ motion[:, 0]
        y = self.b @ (self.eps * motion - linear / 2)
        force = y - self.correction(y)
        error = np.linalg.norm(linear + self.b.T @ force)
        if not np.isfinite(error) or error > 1e-6:
            raise RuntimeError(f"Global equilibrium error {error} at {omega} rad/s")
        opened = np.sum((y[::3] @ self.basis >= self.n0).any(axis=1))
        return q, np.linalg.norm(motion[self.tip]), abs(u[self.tip, 0]), error, opened


def sweep(model, frequencies, step=0.1):
    """细分共振区，以前一解启动。No reference amplitudes enter the solve."""
    last, state = frequencies[0], None
    rows = []
    for target in frequencies:
        count = max(1, int(np.ceil((target - last) / step))) if 5446 <= target <= 5461 else 1
        for omega in np.linspace(last, target, count + 1)[1:]:
            state, amplitude, stick, residual, opened = model.solve(omega, state)
        rows.append((amplitude, stick, residual, opened))
        last = target
    return np.array(rows).T
