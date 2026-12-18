"""TurboTopo with finite contact stiffness. Fixed frequency, one or more harmonics."""

from dataclasses import dataclass
from warnings import catch_warnings, simplefilter

import numpy as np
from scipy.linalg import LinAlgWarning, lstsq, solve

from .dlft import interface_map
from .jenkins import ClosureError, project


@dataclass
class Response:
    q: np.ndarray
    amplitude: float
    fundamental: float
    opened: np.ndarray
    slipped: np.ndarray
    work: float
    input_work: float
    energy_error: float
    residual: float
    closure: float
    iterations: int


def local_tangent(q, law, force):
    """Independent local perturbations. No global finite differences."""
    size = q.shape[1] * q.shape[2]
    step = 1e-5
    probes = q[:, None] + step * np.eye(size).reshape(1, size, 3, -1)
    values = project(probes.reshape(-1, 3, q.shape[2]), law)[0].reshape(probes.shape)
    return ((values - force[:, None]) / step).reshape(len(q), size, size).transpose(0, 2, 1)


class Structure:
    """Cache the zero-frequency map only. Relative displacements are Bx."""

    def __init__(self, fe, b, tip, load):
        self.k, self.c, self.m = (a.toarray() for a in (fe.K, fe.C, fe.M))
        self.b, self.tip = b, tip
        self.f = np.zeros(len(self.k))
        self.f[tip] = load
        self.static = interface_map(self.k, 0, b)

    def at(self, omega, harmonics=1):
        if omega <= 0 or harmonics < 1:
            raise ValueError("Use positive frequency and at least one harmonic")
        maps = [self.static]
        for h in range(1, harmonics + 1):
            w = h * omega
            z = self.k - w**2 * self.m + 1j * w * self.c
            maps.append(interface_map(z, self.f if h == 1 else 0, self.b))
        return Section(self, omega, maps)


class Section:
    """λ = λ₀ + S d. Condense the structure once at each excitation frequency."""

    def __init__(self, structure, omega, maps):
        self.structure, self.omega, self.maps = structure, omega, maps
        n = len(structure.b)
        width = 2 * len(maps) - 1
        self.shape = (n // 3, 3, width)
        offset = np.zeros((n, width))
        s = np.zeros((n, width, n, width))
        s[:, 0, :, 0] = maps[0][1][:, 1:]
        for h, (_, reaction) in enumerate(maps[1:], 1):
            a, b = 2 * h - 1, 2 * h
            offset[:, a], offset[:, b] = reaction[:, 0].real, -reaction[:, 0].imag
            slope = reaction[:, 1:]
            s[:, a, :, a] = s[:, b, :, b] = slope.real
            s[:, a, :, b], s[:, b, :, a] = slope.imag, -slope.imag
        self.offset = offset.ravel()
        self.slope = s.reshape(n * width, -1)

    def solve(self, law, initial=None):
        # Scaling by elastic force avoids directly iterating on small contact deflections.
        stiffness = np.broadcast_to(np.array([law.kn, law.kt, law.kt])[:, None], self.shape)
        slope = self.slope / stiffness.ravel()
        if initial is None:
            q = solve(np.eye(len(slope)) - slope, self.offset)
        else:
            q = initial.ravel().copy()

        def evaluate(x):
            force, opened, slipped, defect = project(x.reshape(self.shape), law)
            residual = force.ravel() - self.offset - slope @ x
            return residual, force, opened, slipped, defect

        for iteration in range(30):
            r, force, opened, slipped, defect = evaluate(q)
            norm = np.linalg.norm(r)
            if norm < 1e-8:
                break
            jac = -slope.copy()
            blocks = local_tangent(q.reshape(self.shape), law, force)
            for i, block in enumerate(blocks):
                rows = slice(i * len(block), (i + 1) * len(block))
                jac[rows, rows] += block
            # If all contacts slide, a constant axial offset may lose its restoring force.
            # Keep every balance equation, even when using a minimum-norm Newton step.
            with catch_warnings():
                simplefilter("error", LinAlgWarning)
                try:
                    step = solve(jac, r)
                except (LinAlgWarning, np.linalg.LinAlgError):
                    step = lstsq(jac, r, cond=1e-12, lapack_driver="gelsy")[0]
            for power in range(10):
                candidate = q - step * 0.5**power
                try:
                    score = np.linalg.norm(evaluate(candidate)[0])
                except ClosureError:
                    continue
                if score < norm:
                    q = candidate
                    break
            else:
                # Report imbalance parallel to the softest static interface direction.
                dc = self.slope[:: self.shape[2], :: self.shape[2]]
                mode = np.linalg.svd(dc)[2][-1]
                component = abs(mode @ r[:: self.shape[2]])
                raise RuntimeError(
                    f"Line search stalled at {self.omega}, residual {norm:.3g}, "
                    f"soft DC component {component:.3g}, sliding {sum(slipped)}"
                )
        else:
            raise RuntimeError(f"No convergence at {self.omega}, residual {norm:.3g}")
        q = q.reshape(self.shape)
        d = (q / stiffness).reshape(len(self.structure.b), -1)
        amplitude, fundamental, residual, supplied, damped = self.recover(d, force.reshape(d.shape))
        work = 0.0
        for h in range(1, len(self.maps)):
            a, b = 2 * h - 1, 2 * h
            work += (
                np.pi
                * h
                * np.sum(force[:, 1:, a] * q[:, 1:, b] - force[:, 1:, b] * q[:, 1:, a])
                / law.kt
            )
        balance = abs(supplied - damped - work)
        return Response(
            q,
            amplitude,
            fundamental,
            opened,
            slipped,
            work,
            supplied,
            balance,
            residual,
            max(defect),
            iteration,
        )

    def recover(self, d, force):
        """Rebuild all 268 equations, including the static preload compensation."""
        s = self.structure
        norm2, amp2, supplied, damped = 0.0, 0.0, 0.0, 0.0
        for h, (motion, _) in enumerate(self.maps):
            w = h * self.omega
            a, b = 2 * h - 1, 2 * h
            dh = d[:, a] - 1j * d[:, b] if h else d[:, 0]
            fh = force[:, a] - 1j * force[:, b] if h else force[:, 0]
            x = motion[:, 0] + motion[:, 1:] @ dh
            r = (s.k - w**2 * s.m + 1j * w * s.c) @ x + s.b.T @ fh
            if h == 1:
                r -= s.f
                supplied = -np.pi * (s.f @ x.imag)
                fundamental = abs(x[s.tip])
            damped += np.pi * h * w * np.vdot(x, s.c @ x).real
            norm2 += np.linalg.norm(r) ** 2
            amp2 += abs(x[s.tip]) ** 2
        if not np.isfinite(norm2) or norm2 > 1e-10:
            raise RuntimeError(f"Full equilibrium error at {self.omega}: {np.sqrt(norm2)}")
        return np.sqrt(amp2), fundamental, np.sqrt(norm2), supplied, damped
