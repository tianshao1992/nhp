"""双界面的凝聚与频率导数 / Two shared-node joints, derivatives per Hz."""

from functools import partial
from importlib import import_module
from math import tau

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.optimize import brentq

chain = import_module("examples.2010_reduced_frf.run")
COMPLIANCE = np.diag([1e-8, 1e-7])  # 两根弹簧的 1/k，单位 m/N


def specimen():
    """P = [p, Bᵀ]. 第 12 块同时受到两根弹簧的反力。"""
    model, ports = chain.chain()
    e = np.eye(model.Nf)
    return model, np.column_stack((ports, e[11] - e[7]))


def dynamic(model, hz):
    """复动刚度与导数 / The structural loss factor is frequency independent."""
    z = chain.stiffness(model, hz)
    dz = 1j * tau * model.C.numpy() - 2 * tau**2 * hz * model.M.numpy()
    return z, dz


def flexibility(model, ports, hz):
    """H = PᵀZ⁻¹P. 复对称矩阵用转置，不取复共轭。"""
    z, dz = dynamic(model, hz)
    x = np.linalg.solve(z, ports)
    return ports.T @ x, -x.T @ dz @ x


def condensed(h, dh):
    """仅求界面反力 / Solve for both reactions, then recover tip motion."""
    a = lu_factor(h[1:, 1:] + COMPLIANCE)
    force = lu_solve(a, h[1:, 0])
    df = lu_solve(a, dh[1:, 0] - dh[1:, 1:] @ force)
    tip = h[0, 0] - h[0, 1:] @ force
    dtip = dh[0, 0] - dh[0, 1:] @ force - h[0, 1:] @ df
    return np.r_[tip, force], np.r_[dtip, df]


def direct(model, ports, hz):
    """独立全阶基准 / Solve displacement and reactions in one saddle system."""
    z, dz = dynamic(model, hz)
    p, b = ports[:, 0], ports[:, 1:]
    factor = lu_factor(np.block([[z, b], [b.T, -COMPLIANCE]]))
    x = lu_solve(factor, np.r_[p, 0, 0])
    dx = lu_solve(factor, np.r_[-dz @ x[:-2], 0, 0])
    return np.r_[p @ x[:-2], x[-2:]], np.r_[p @ dx[:-2], dx[-2:]]


def responses(modes=5, reference=6.0):
    """固定参考点，仅在此处求一次全阶柔度 / One full port solve per reference."""
    model, ports = specimen()
    reduced, projected = chain.reduce_model(model, ports, modes)
    h, dh = flexibility(model, ports, reference)
    hr, dhr = flexibility(reduced, projected, reference)
    offset, slope = h - hr, dh - dhr

    def evaluate(hz, value=0, gradient=0):
        y, dy = flexibility(reduced, projected, hz)
        return condensed(y + value + (hz - reference) * gradient, dy + gradient)

    return {
        "full": partial(direct, model, ports),
        "modal": evaluate,
        "constant": partial(evaluate, value=offset),
        "linear": partial(evaluate, value=offset, gradient=slope),
    }


def peak(response, lower=6.0, upper=6.8):
    """求指定频窗内的局部峰 / Stationarity of |x_tip|²/2, checked on both sides."""

    def gradient(hz):
        x, dx = response(hz)
        return (x[0].conjugate() * dx[0]).real

    if not (lower < upper and gradient(lower) > 0 > gradient(upper)):
        raise ValueError("Expected a positive-to-negative slope bracket")
    hz = brentq(gradient, lower, upper)
    step = min(1e-4, (hz - lower) / 2, (upper - hz) / 2)
    amplitude = abs(response(hz)[0][0])
    if not all(abs(response(f)[0][0]) < amplitude for f in (hz - step, hz + step)):
        raise ArithmeticError("The stationary point failed the local maximum check")
    return hz, amplitude
