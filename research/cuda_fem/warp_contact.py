"""Sampled Jenkins AFT. Compare batched force/Jv and independent full-field HB solves.

Timings include host input and return of the output. Preallocate operators and warm up
before the batch trials. For the field problem count the complete ContactHarmonics.solve
call with cached linear responses, including its independent reaction check.
"""

import argparse
import json
from math import pi
from statistics import median
from time import perf_counter

import numpy as np
import torch

from nhp import HBConfig
from nhp.fem import ContactHarmonics
from nhp.forces import Friction
from nhp.forces.analytic.fourier import sampled_basis
from nhp.forces.analytic.sampled_friction import prepare
from research.sparse_solvers.contact_harmonics import chain, full_reference


def _pairs(d):
    return np.stack((d.real, -d.imag), axis=1)


def _phasor(pairs):
    return pairs[:, 0] - 1j * pairs[:, 1]


def _timed(functions, repeat, check):
    """One warm-up per path. Rotate the execution order and check every result."""
    if repeat < 1:
        raise ValueError("repeat must be positive")
    times = {name: [] for name in functions}
    for i in range(repeat + 1):
        for key in reversed(functions) if i % 2 else functions:
            start = perf_counter()
            result = functions[key]()
            elapsed = 1000 * (perf_counter() - start)
            check(key, result)
            if i:
                times[key].append(elapsed)
    return dict(trials_ms=times, median_ms={name: median(t) for name, t in times.items()})


def _fixture(contacts, cfg):
    """Mixed opening/slip, all-stick and open histories with non-identical contacts."""
    rng = np.random.default_rng(731)
    laws = tuple(
        Friction((2 * i, 2 * i + 1), 2.0 + i / contacts, 4.0, (0.15, 10.0, -2.0)[i % 3], 0.3)
        for i in range(contacts)
    )
    shape = (cfg.harmonics + 1, 2 * contacts)

    def coefficients():
        q = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        q[0] = q[0].real
        return q * 0.003

    d, v = coefficients(), coefficients()
    d[1, ::2] += 0.23 - 0.034j
    d[1, 1::2] -= 0.021 + 0.093j
    return laws, d, v


def _reference(laws, cfg, d, v):
    """Existing analytic sampled law, local dense tangent blocks outside the timer."""
    basis, _ = sampled_basis(len(d), cfg.samples)
    f, df = np.empty_like(d), np.empty_like(v)
    for law in laws:
        q = _pairs(d[:, law.DOF])
        dx = _pairs(v[:, law.DOF]).ravel()
        x = torch.from_numpy((basis @ q.reshape(-1, 2)).T)
        state = prepare(law, q, cfg.samples, displacement=x)
        f[:, law.DOF] = _phasor(state.force)
        df[:, law.DOF] = _phasor((state.jacobian[:, : dx.size] @ dx).reshape(q.shape))
    return f, df


def _numpy_operator(laws, cfg):
    """CPU matrix-free comparator. Vectorize over contacts, propagate the offset and Jv."""
    basis, projection = sampled_basis(cfg.harmonics + 1, cfg.samples)
    kx, ky, n0, mu = np.array([(law.kx, law.ky, law.n0, law.mu) for law in laws]).T

    def evaluate(d, v):
        def history(q):
            return (basis @ _pairs(q).reshape(-1, q.shape[1])).reshape(cfg.samples, -1, 2)

        x, y = history(d).transpose(2, 0, 1)
        dx, dy = history(v).transpose(2, 0, 1)
        normal = np.maximum(n0 + ky * y, 0)
        dn = np.where(normal > 0, ky * dy, 0)
        # Tangential force = Kx + c. Clip c to the current Coulomb interval.
        lo, hi = -mu * normal - kx * x, mu * normal - kx * x
        dlo, dhi = -mu * dn - kx * dx, mu * dn - kx * dx
        c, dc = np.stack((lo[0], hi[0])), np.stack((dlo[0], dhi[0]))
        for i in range(1, cfg.samples):
            dc = np.where(c < lo[i], dlo[i], np.where(c > hi[i], dhi[i], dc))
            c = np.clip(c, lo[i], hi[i])
        c, dc = c.mean(axis=0), dc.mean(axis=0)
        shear, ds = np.empty_like(x), np.empty_like(dx)
        for i in range(cfg.samples):
            dc = np.where(c <= lo[i], dlo[i], np.where(c >= hi[i], dhi[i], dc))
            c = np.clip(c, lo[i], hi[i])
            shear[i], ds[i] = kx * x[i] + c, kx * dx[i] + dc

        def project(t, n):
            samples = np.stack((t, n), axis=-1).reshape(cfg.samples, -1)
            return _phasor((projection @ samples).reshape(len(d), 2, -1))

        return project(shear, normal - np.maximum(n0, 0)), project(ds, dn)

    return evaluate


def batch(contacts, device, repeat):
    """Force and one real directional derivative. All cases use 64-bit arithmetic."""
    from nhp.harmonic.warp_contact import WarpContact

    cfg = HBConfig(5, 128, "analytic")
    laws, d, v = _fixture(contacts, cfg)
    reference = _reference(laws, cfg, d, v)
    warp = WarpContact(laws, cfg, device=device)
    cpu = _numpy_operator(laws, cfg)
    errors = {}

    def check(key, result):
        for name, a, b in zip(("force", "jvp"), result, reference, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-10, equal_nan=False)
            field = key + "_" + name + "_max_abs"
            errors[field] = max(errors.get(field, 0), float(np.max(abs(a - b))))

    times = _timed({"numpy": lambda: cpu(d, v), "warp": lambda: warp.evaluate(d, v)}, repeat, check)
    return dict(contacts=contacts, harmonics=cfg.harmonics, samples=cfg.samples, **times, **errors)


def _state(result, fe, loads, b, omega, law, samples):
    d, x = result.displacement, result.x
    basis, _ = sampled_basis(len(d), samples)
    history = (basis @ _pairs(d).reshape(-1, 2)).T
    force = law.get_f(torch.from_numpy(history), None, None).numpy()
    normal = np.maximum(law.n0 + law.ky * history[1], 0)
    cap = (normal > 0) & np.isclose(abs(force[0]), law.mu * normal, atol=1e-12, rtol=0)
    # Discrete slip requires a change of stick offset between closed samples.
    # Do not count an isolated touch of the cap or the first re-contact sample.
    offset = force[0] - law.kx * history[0]
    slip = cap & (np.roll(normal, 1) > 0) & (abs(offset - np.roll(offset, 1)) > 1e-12)
    # For phasor a - ib, cycle work = pi sum h Im(F_h · conj(d_h)).
    h = np.arange(len(d))[:, None]
    work = pi * np.sum(h * (result.reaction * d.conj()).imag)
    external = pi * np.sum(h * ((loads @ b.T).T * x.conj()).imag)
    damping = pi * omega * np.sum(h**2 * ((fe.C @ x.T).T * x.conj()).real)
    defect = abs(external - damping - work) / max(abs(external), abs(work), 1e-30)
    if not (work > 0 and defect <= 1e-8 and 0 < slip.sum() < samples and np.any(normal == 0)):
        raise ArithmeticError("Expected partial opening, sliding and positive balanced work")
    return dict(
        open_samples=int((normal == 0).sum()),
        limit_samples=int(cap.sum()),
        sliding_samples=int(slip.sum()),
        contact_work=float(work),
        work_defect=float(defect),
    )


def field(device, repeat, harmonics=3, samples=128):
    """One interface in an eight-DOF damped chain. No shared nonlinear starting state."""
    fe, ports, loads = chain(4)
    omega = 1.4
    cfg = HBConfig(harmonics, samples, "analytic")
    b = np.zeros((harmonics + 1, 2), complex)
    b[1] = [1, -1j]
    law = Friction((0, 1), 2.0, 4.0, 0.15, 0.3)
    full = full_reference(fe, loads, cfg)(omega, b, law)
    solver = ContactHarmonics(fe, ports, loads)
    args = omega, b, law, cfg
    ref = solver.solve(*args, max_err=1e-11)
    states = {}

    def check(key, result):
        if result.factorizations or not result.field_residual <= 1e-8:
            raise ArithmeticError("Expected verified field and cached linear responses")
        err = np.linalg.norm(result.x - full) / np.linalg.norm(full)
        if not err <= 1e-8:
            raise ArithmeticError(f"Full Newton reference disagreement: {err}")
        np.testing.assert_allclose(
            result.reaction, ref.reaction, atol=1e-9, rtol=1e-8, equal_nan=False
        )
        states[key] = dict(
            full_error=float(err),
            residual=float(result.field_residual),
            port_mismatch=float(result.mismatch),
            tangential_amplitude=float(abs(result.displacement[1, 0])),
            **_state(result, fe, loads, b, omega, law, samples),
        )
        if key == "warp":
            for name in ("open_samples", "limit_samples", "sliding_samples", "contact_work"):
                np.testing.assert_allclose(
                    states[key][name], states["lm"][name], atol=1e-10, rtol=1e-8
                )

    times = _timed(
        {
            "lm": lambda: solver.solve(*args, max_err=1e-11),
            "warp": lambda: solver.solve(*args, max_err=1e-11, warp_device=device),
        },
        repeat,
        check,
    )
    return dict(harmonics=harmonics, samples=samples, omega=omega, **times, **states)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    results = dict(
        device=args.device,
        repeat=args.repeat,
        batch=[batch(n, args.device, args.repeat) for n in (1, 32, 128)],
        field=[field(args.device, args.repeat, h, n) for h, n in ((3, 128), (3, 256), (5, 256))],
    )
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    main()
