"""18 叶调谐行波 / Check the spatial reduction at each temporal harmonic."""

import argparse
from math import pi, tau
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from nhp import HBConfig, NewtonSolver
from nhp.fem import craig_bampton
from nhp.fem.cyclic import cyclic
from nhp.forces import Friction
from nhp.forces.analytic.friction import prepare, state_durations
from nhp.harmonic import solve_receptance
from nhp.tools.Results import write_csv
from research.cuda_fem.reduction_benchmark import rotor
from research.cuda_fem.run import MATERIAL, ORDER, ring_problem
from research.full_annulus.academic import PITCH, SECTORS, make_blocks, read_sector
from research.full_annulus.assembly import tetrahedra

# 保留上一算例的接头，用 µm、N 表示。Same artificial 45° links in local axes.
ROTATION = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
LOAD = np.array([1.0, 0.1])


def jump(h):
    """r_h = B_h u_h. Action and reaction cancel exactly for zero spatial order."""
    return (1 - np.exp(-1j * (h * ORDER % SECTORS) * PITCH)) * ROTATION


def sector_system():
    """独立单元装配 / Complex dynamic stiffness and two port load columns."""
    mesh = read_sector()
    free, m, k = make_blocks(mesh, tetrahedra(mesh.x, mesh.cells, **MATERIAL))
    ports = 3 * np.flatnonzero(free == mesh.load).item() + np.array([0, 2])
    rhs = np.zeros((3 * len(free), 2))
    rhs[ports] = np.eye(2)

    def system(h, w):
        phase = (h * ORDER % SECTORS) * PITCH
        mass = cyclic(*m, phase)
        z = cyclic(*k, phase) + (4j * w - w * w) * mass
        return z, mass, rhs, ports

    return system


def reference():
    """完整扇区 / Direct cyclic T4 solves without modal truncation."""
    system = sector_system()

    def solve(h, w):
        z, mass, rhs, ports = system(h, w)
        x = splu(z.tocsc()).solve(rhs)
        if not np.linalg.norm(z @ x - rhs) < 1e-7:
            raise ArithmeticError("Full sector linear equations failed")
        return x[ports], x.conj().T @ (mass @ x)

    return solve


def reduced(fe):
    """对全环施加行波 / Measure port motion and check for leakage into other waves."""
    mass, stiffness = fe.M.toarray(), fe.K.toarray()

    def solve(h, w):
        wave = np.exp(-1j * (h * ORDER % SECTORS) * PITCH * np.arange(SECTORS))
        rhs = np.zeros((len(mass), 2), complex)
        rhs[: 2 * SECTORS] = np.kron(wave[:, None], np.eye(2))
        x = np.linalg.solve(stiffness + (4j * w - w * w) * mass, rhs)
        port = rhs.conj().T @ x / SECTORS
        mismatch = x[: 2 * SECTORS] - rhs[: 2 * SECTORS] @ port
        if not np.linalg.norm(mismatch) < 1e-6 * np.linalg.norm(x[: 2 * SECTORS]):
            raise ArithmeticError("Reduced basis broke cyclic symmetry")
        return port, x.conj().T @ mass @ x / SECTORS

    return solve


def models(cuda=False):
    case = rotor()
    v, _, _ = craig_bampton(case.fe, case.boundary, 18, cuda=cuda, enrich=True)
    larger, _, _ = craig_bampton(case.fe, case.boundary, 54, cuda=cuda, enrich=True)
    if v.shape[1] != 90 or larger.shape[1] != 126:
        raise ArithmeticError("Unexpected rank of the dynamic correction")
    cb90 = case.fe.project(v)
    return cb90, {
        "full": reference(),
        "CB54": reduced(case.fe.project(v[:, :54])),
        "CB90": reduced(cb90),
        "CB126": reduced(case.fe.project(larger)),
    }


def transfer(solve, hz, order):
    """G in µm/N. Kinetic Gram matrix in SI units, for independent damping work."""
    blocks = [solve(h, tau * hz * h) for h in range(1, order + 1)]
    g = np.zeros((order + 1, 2, 2), complex)
    g[1:] = [pair[0] for pair in blocks]
    gram = np.zeros_like(g)
    gram[1:] = [pair[1] for pair in blocks]
    return 1e6 * g, gram


def response(blocks, hz, order, *, mu=0.3, samples=None, initial=None):
    """Re-solve contact for each model. Do not simply replay the reduced force."""
    g, mass = (a[: order + 1] for a in blocks)
    B = np.stack([jump(h) for h in range(order + 1)])
    adjoint = B.conj().transpose(0, 2, 1)
    free = np.zeros((order + 1, 2), complex)
    free[1] = B[1] @ g[1] @ LOAD
    law = Friction((0, 1), 1.0, 2.0, 1.0, mu, integration="event" if samples is None else "aft")
    config = HBConfig(order, max(128, 2 * order + 1) if samples is None else samples, "analytic")
    d, t = solve_receptance(B @ g @ adjoint, free, law, config, initial=initial)
    p = -np.einsum("hij,hj->hi", adjoint, t)
    p[1] += LOAD
    u = np.einsum("hij,hj->hi", g, p)
    error = np.max(abs(d - np.einsum("hij,hj->hi", B, u)))
    h = np.arange(order + 1)
    work = pi * np.sum(t.conj() * (1j * h[:, None] * d), axis=0).real
    drive = pi * np.vdot(LOAD, 1j * u[1]).real
    damping = 4 * pi * tau * hz * 1e6 * np.einsum("hi,hij,hj,h->", p.conj(), mass, p, h * h).real
    defect = abs(drive - work.sum() - damping) / abs(drive)
    if not (error < 2e-10 and defect < 1e-6 and drive > 0):
        raise ArithmeticError((error, defect, drive))
    # 由法向位移恢复总法向力，包含预载。Oversample the normal force for its peak.
    y = np.fft.irfft(d[:, 1], n=16384) * 8192 + 0.5 * d[0, 1].real
    normal = np.maximum(law.n0 + law.ky * y, 0.0)
    pairs = np.stack((d.real, -d.imag), axis=1)
    law.integration = "event"
    spans = state_durations(prepare(law, pairs, config.samples))
    opening = sum(dt for mode, dt, _ in spans if mode == "open") / tau
    sliding = sum(dt for mode, dt, _ in spans if mode in ("positive", "negative")) / tau
    return (
        u,
        d,
        t,
        dict(
            x_um=abs(u[1, 0]),
            peak_N=normal.max(),
            open_fraction=opening,
            slip_fraction=sliding,
            loss_uJ=work[0],
            normal_work_uJ=work[1],
            work_defect=defect,
            residual_um=error,
        ),
    )


def sampling_check(fe, hz=140.0):
    """比较全环与单接头。Only a phase-aligned grid preserves the sampled travelling wave."""
    wave = np.exp(-1j * ORDER * PITCH * np.arange(SECTORS))
    blocks = transfer(reduced(fe), hz, 1)
    rows = []
    for nt in (128, 144, 288, 576):
        hb = ring_problem(fe, samples=nt)
        q = NewtonSolver(hb, max_err=1e-11).solve_w_X(tau * hz).numpy().reshape(4, -1)
        ring = 1e6 * (q[2] - 1j * q[3])[: 2 * SECTORS].reshape(SECTORS, 2)
        u, *_ = response(blocks, hz, 1, samples=nt)
        difference = np.linalg.norm(ring - wave[:, None] * u[1]) / np.linalg.norm(ring)
        if nt % 9 == 0 and not difference < 1e-7:
            raise ArithmeticError("Aligned full ring disagrees with condensed wave")
        rows.append(
            dict(samples=nt, ring_um=abs(ring[0, 0]), wave_um=abs(u[1, 0]), error=difference)
        )
    return rows


def compare_spectrum(case, name, u0, u, t0, t, g0, g):
    norm = np.linalg.norm
    for h in range(1, len(u)):
        # 同时给绝对差，避免微弱高次项放大相对误差。Scale by the fundamental.
        yield dict(
            **case,
            model=name,
            h=h,
            wave=h * ORDER % SECTORS,
            full_um=norm(u0[h]),
            rom_um=norm(u[h]),
            diff_um=norm(u[h] - u0[h]),
            scaled=norm(u[h] - u0[h]) / norm(u0[1]),
            diff_N=norm(t[h] - t0[h]),
            flexibility_error=norm(g[h] - g0[h]) / norm(g0[h]),
        )


def study(systems, frequencies=(132, 140, 148, 155, 160, 165)):
    """Compare at equal H first. Increase H separately in the unreduced sector."""
    rows, spectrum = [], []
    for hz in frequencies:
        blocks = {
            key: transfer(solve, hz, 21 if key == "full" else 11) for key, solve in systems.items()
        }
        for mu in (0.30, 0.06):
            last = None
            for order in (1, 7, 11, 15, 21):
                # 低阶解只作初值。Rebalance every retained harmonic, including old ones.
                seed = None if last is None else np.pad(last, ((0, order + 1 - len(last)), (0, 0)))
                u0, last, t0, stats = response(blocks["full"], hz, order, mu=mu, initial=seed)
                case = dict(hz=hz, mu=mu, H=order)
                rows.append(dict(**case, model="full", **stats))
                if order != 11:
                    continue
                for name, values in blocks.items():
                    if name == "full":
                        continue
                    u, _, t, stats = response(values, hz, order, mu=mu)
                    rows.append(dict(**case, model=name, **stats))
                    spectrum.extend(
                        compare_spectrum(case, name, u0, u, t0, t, blocks["full"][0], values[0])
                    )
        print(f"{hz} Hz validated", flush=True)
    return rows, spectrum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="cuDSS for the CB bases only")
    args = parser.parse_args()
    folder = Path(__file__).parent / "results"
    fe, systems = models(args.cuda)
    write_csv(folder / "sampling.csv", sampling_check(fe))
    rows, spectrum = study(systems)
    write_csv(folder / "contact.csv", rows)
    write_csv(folder / "spectrum.csv", spectrum)
