"""整盘预压离散 / EO4, eight compliant joints. Blade matrices remain identical."""

from dataclasses import dataclass
from math import tau

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import root
from scipy.sparse.linalg import splu

from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare
from research.shroud.run import PITCH

from .model import ALPHA, BETA, geometry, modes

# 接头 j 跨叶片 j 与 j+1 / p_j = p0 (1 + s d_j / 100), s in percentage points.
DIRECTION = np.array([1.0, -0.4, 0.6, -1.0, 0.2, -0.8, 0.5, -0.1])


def kernels(hz, order=3):
    """Load columns [axial pair, normal pair, drive], rows [axial jump, compression, axial motion]."""
    if not 0 < hz < np.inf or order < 1:
        raise ValueError("expected positive frequency and harmonic order")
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

    def __init__(self, kernel, *, single=False):
        nh = len(kernel)
        if single:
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
        forced = a[1, :, :, :, 2] @ ((-1.0) ** np.arange(n))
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

        def contact(q):
            local = [prepare(law, coeff, 128) for law, coeff in zip(laws, q.reshape(self.shape))]
            f = np.stack([part.force for part in local]).ravel()
            k = block_diag(*[part.jacobian[:, : 4 * nh] for part in local])
            fp = block_diag(
                *[part.jacobian[:, 4 * nh + part.parameters.index("n0"), None] for part in local]
            )
            return f, k, fp

        def equations(q):
            f, k, _ = contact(q)
            return q - self.q0 + self.g @ f, np.eye(len(q)) + self.g @ k

        x0 = self.q0 if seed is None else np.asarray(seed).reshape(self.q0.shape)
        q = root(equations, x0, jac=True, tol=1e-11).x
        f, k, fp = contact(q)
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


def compare(hz, mean=0.5):
    """逐叶对比 / Fixed-frequency ratios, with an independent tuned sector solve."""
    kernel = kernels(hz)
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


def main():
    from .output import COLORS, plot, save, table

    first = "2004_mistuned_contacts"
    second = "2017_mistuning_sensitivity"
    frequencies = (2700, 2800)
    responses, slopes = [], []
    for hz in frequencies:
        response, slope = compare(hz)
        responses.extend(response)
        slopes.extend(slope)
        worst = max(response, key=lambda r: r["ratio"])
        print(
            f"{hz} Hz   max ratio {worst['ratio']:.6f} at blade {worst['blade']}   "
            f"max derivative error {max(r['abs_error_um_per_pp'] for r in slope):.3g} um/pp"
        )
    table(first, "mistuning", responses)
    table(second, "sensitivity", slopes)

    blades = np.arange(1, 9)
    fig, (p, ratio) = plot()
    fig.suptitle("Tuned blades, unequal shroud preloads   /   EO4, H = 3")
    p.bar(blades, DIRECTION * 10, color=np.where(DIRECTION > 0, COLORS[0], COLORS[2]))
    p.set(
        xlabel="Joint from blade j to the next",
        ylabel="Preload deviation (%)",
        title="Mean preload 0.5 N",
        xticks=blades,
    )
    ratio.axhline(1, color="#444", linestyle="--", linewidth=1)
    for hz, marker in zip(frequencies, ("o", "s")):
        r = [v["ratio"] for v in responses if v["frequency_Hz"] == hz]
        ratio.plot(blades, r, marker=marker, label=f"{hz} Hz")
    ratio.set(
        xlabel="Blade",
        ylabel="Amplitude / tuned amplitude",
        title="Axial fundamental at fixed frequency",
        xticks=blades,
    )
    ratio.legend(frameon=False)
    save(first, "mistuning", fig)

    fig, axes = plot(2, 2)
    fig.suptitle("Tuned state   /   Sensitivity to joint preload, fixed frequency")
    for col, hz in enumerate(frequencies):
        group = [r for r in slopes if r["frequency_Hz"] == hz]
        matrix = np.array([[r[f"dA_dp{j}_um_per_N"] for j in blades] for r in group])
        top, bottom = axes[:, col]
        bound = abs(matrix).max()
        top.grid(False)
        image = top.imshow(
            matrix, cmap="RdBu_r", vmin=-bound, vmax=bound, extent=(0.5, 8.5, 8.5, 0.5)
        )
        top.set(
            xlabel="Perturbed joint",
            ylabel="Observed blade",
            xticks=blades,
            yticks=blades,
            title=f"{hz} Hz",
        )
        fig.colorbar(image, ax=top, label="Amplitude derivative (µm/N)")
        bottom.bar(blades, [r["dA_ds_um_per_pp"] for r in group], label="Implicit")
        bottom.plot(
            blades,
            [r["fd_um_per_pp"] for r in group],
            "x",
            color=COLORS[1],
            markersize=8,
            markeredgewidth=2,
            label="Re-solved ±0.01 pp",
        )
        bottom.set(
            xlabel="Blade",
            ylabel="Directional derivative (µm/pp)",
            xticks=blades,
            title=f"{hz} Hz   /   Zero-mean preload pattern",
        )
        bottom.legend(frameon=False, ncol=2, loc="upper center")
        bottom.margins(y=0.26)
    save(second, "sensitivity", fig)


if __name__ == "__main__":
    main()
