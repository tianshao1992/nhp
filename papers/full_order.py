"""逐谐波全阶稀疏凝聚 / Independent FE reference for the tuned EO4 joint."""

from copy import copy
from math import pi, tau

import numpy as np
import torch

from nhp import HarmonicBalance
from nhp.harmonic import solve_receptance

from .disk import ALPHA, BETA, Joint, factor
from .response import amplitude, contact, slope


def columns(sector, h, omega, solver):
    """U = Z⁻¹P*, with two derivatives w.r.t. fundamental angular frequency."""
    w = h * omega
    m, k, ports = sector.mass, sector.stiffness, sector.ports
    with factor(sector.dynamic(w) if h else k, solver) as solve:
        u = solve(ports.conj().T)
        transfer = np.zeros((3, 2, 3), complex)
        p = 1e6 * ports[:2]
        transfer[0] = p @ u
        if h:

            def derivative(v):
                return h * ((1j * ALPHA - 2 * w) * (m @ v) + 1j * BETA * (k @ v))

            du = solve(-derivative(u))
            d2u = solve(2 * h**2 * (m @ u) - 2 * derivative(du))
            transfer[1], transfer[2] = p @ du, p @ d2u
    return u, transfer


def phasor(q):
    a, b = q.detach().numpy().reshape(-1, 2, 2).transpose(1, 0, 2)
    return a - 1j * b


class Reference(Joint):
    """One frequency, many preload cases. No modal basis in the equilibrium equations."""

    def __init__(self, joint, hz, solver="scipy"):
        if joint.eo % 8 != 4 or not np.isfinite(hz) or hz <= 0:
            raise ValueError("require EO4 and positive frequency")
        self.h, self.eo, self.drive = joint.h, joint.eo, joint.drive
        self.hz, self.sectors = hz, joint.sectors
        self.fields, derivatives = zip(
            *(columns(s, h, tau * hz, solver) for h, s in enumerate(self.sectors))
        )
        self.derivatives = np.stack(derivatives, axis=1)

    def transfer(self, omega):
        if omega != tau * self.hz:
            raise ValueError("recompute FE receptances at the requested frequency")
        return self.derivatives

    def response(self, hb, seed):
        """Solve the displacement equation, verify the force equation and reconstruct u."""
        if hb.model is not self and (
            hb.model.eo != self.eo
            or hb.model.drive != self.drive
            or len(hb.model.sectors) != len(self.h)
            or any(s is not t for s, t in zip(hb.model.sectors, self.sectors))
        ):
            raise ValueError("expected the same FE sectors, order and excitation")
        g = self.derivatives[0]
        free = np.zeros_like(g[:, :, 2])
        free[1] = self.drive * g[1, :, 2]
        d, reaction = solve_receptance(
            g[:, :, :2], free, hb.fn, hb.config, initial=phasor(seed), reuse_state=True
        )
        q = torch.from_numpy(np.stack((d.real, -d.imag), axis=1)).reshape(1, -1)
        full = HarmonicBalance(self, self, copy(hb.fn), hb.config)
        r, _ = full.equilibrium(q, full.scalar(tau * self.hz), False)
        check = self.balance(d, reaction, contact(full, q)["loss_uJ"])
        check["force_N"] = r.abs().max().item()
        if not check["force_N"] < 1e-7:
            raise ArithmeticError(f"force equation failed: {check}")
        return full, q, check

    def balance(self, d, reaction, loss):
        """All harmonics in SI, per-sector work in µJ. Include the mean in force balance."""
        field = jump = supplied = damping = 0.0
        for h, (s, u) in enumerate(zip(self.sectors, self.fields)):
            load = np.r_[-reaction[h], self.drive if h == 1 else 0]
            x = u @ load
            w = tau * self.hz * h
            kx, mx = s.stiffness @ x, s.mass @ x
            cx = ALPHA * mx + BETA * kx
            r = kx - w**2 * mx + 1j * w * cx - s.ports.conj().T @ load
            field = max(field, np.linalg.norm(r))
            y = 1e6 * (s.ports @ x)
            jump = max(jump, np.max(abs(y[:2] - d[h])))
            if h == 1:
                supplied = -pi * self.drive * y[2].imag
            damping += 1e6 * pi * h * w * np.vdot(x, cx).real
        defect = abs(supplied - damping - loss)
        if not (field < 1e-7 and jump < 1e-8 and defect < 1e-6 and damping >= 0):
            raise ArithmeticError(f"FE check failed: {field=} N, {jump=} µm, {defect=} µJ")
        return dict(
            field_N=field, jump_um=jump, input_uJ=supplied, viscous_uJ=damping, balance_uJ=defect
        )


def stationary(hb, hz, seed, solver="scipy"):
    """Correct a nearby ROM peak by exact FE solves. Rebuild Z after every frequency step."""
    for i in range(5):
        ref = Reference(hb.model, hz, solver)
        full, seed, check = ref.response(hb, seed)
        gradient = slope(full, hz, seed)
        curvature = full.peak_curvature(tau * hz, hb.fn.n0, seed, "n0").item()
        if not curvature < 0:
            raise ArithmeticError("not in the basin of a smooth maximum")
        # H = A²/2. dH/dω = A (dA/df)/(2π).
        step = amplitude(seed) * gradient / (tau**2 * curvature)
        if abs(gradient) < 1e-8 and abs(step) < 1e-5:
            # Single-blade slope vs Hz, but H″ is for the jump vs angular frequency.
            check.update(slope_um_Hz=gradient / 2, curvature=curvature, iterations=i + 1)
            return full, hz, seed, check
        if not abs(step) < 1:
            raise ArithmeticError("FE correction outside the 1 Hz local window")
        hz -= step
    raise ArithmeticError("FE peak did not converge")
