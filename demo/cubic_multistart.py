"""Wang et al. (2022), §4.1 — 70 Hz 多起点交叉核验 / Independent multistart check.

python -m demo.cubic_multistart

保留论文的三个等宽扰动区间。Use fixed-size Latin hypercubes instead of
adaptive optimized designs, and eliminate all but the spring extension.
有限次搜索可能漏解。A finite search cannot certify completeness.
"""

from math import tau
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.special import ndtri
from scipy.stats import qmc

from demo.cubic_isola import build
from nhp import CubicSearch, NewtonSolver
from nhp.forces.analytic.fourier import sampled_basis


def _main_branch(problem):
    """从 60 Hz 的唯一单谐波根出发 / Never enumerate seeds at 70 Hz."""
    (q,) = CubicSearch(problem).seeds(60 * tau)
    solver = NewtonSolver(problem, max_iter=30, max_err=1e-11)
    for hz in range(60, 71):
        q = solver.solve_w_X(hz * tau, q)
    return q


def _condense(problem, w):
    """x₄ = x₃ + r. Eliminate x₁,x₂,x₃ exactly at DC and every harmonic."""
    slots = np.r_[0, 2 : 2 * problem.Nh]  # 去掉 sin(0) / omit only the dummy sine
    indices = (4 * slots[:, None] + np.arange(4)).ravel()
    A = problem.matrix(w)[0].numpy()[np.ix_(indices, indices)]
    f = problem.forcing(w)[0].numpy()[indices]
    T = np.eye(4)
    T[3, 2] = 1
    # 非线性力只进入 r 方程 / Tᵀ[0, 0, −1, 1]ᵀ = [0, 0, 0, 1]ᵀ.
    T = np.kron(np.eye(len(slots)), T)
    D, F = T.T @ A @ T, T.T @ f
    u = np.flatnonzero(indices % 4 != 3)
    r = np.flatnonzero(indices % 4 == 3)

    # 线性部分只解一次 / Recover all physical coordinates as q = Q [1, r]ᵀ.
    Q = np.zeros((len(indices), 1 + len(slots)))
    Q[r, 1:] = np.eye(len(slots))
    Q[u] = np.linalg.solve(D[np.ix_(u, u)], np.column_stack((F[u], -D[np.ix_(u, r)])))
    Q = T @ Q
    L = A[r] @ Q
    L[:, 0] -= f[r]
    B, P = sampled_basis(problem.Nh, problem.config.samples)
    B, P = B[:, slots], P[slots] * problem.fn.k

    def residual(x):
        return L[:, 0] + L[:, 1:] @ x + P @ (B @ x) ** 3

    def jacobian(x):
        return L[:, 1:] + (P * (3 * (B @ x) ** 2)) @ B

    def recover(x):
        full = np.zeros(problem.size)
        full[indices] = Q[:, 0] + Q[:, 1:] @ x
        return problem.coefficients(full)

    return residual, jacobian, recover


def _starts(center, count, seed, weighted):
    """每段分层采样半径和随机方向 / Stratify radius and Gaussian directions."""
    design = qmc.LatinHypercube(d=len(center) + 1, seed=seed)
    order = np.maximum(1, (np.arange(len(center)) + 1) // 2)
    for segment in range(3):
        samples = design.random(count)
        radius = (segment + samples[:, :1]) * (1e-3 / 3)
        directions = ndtri(samples[:, 1:])
        if weighted:
            # 保留 1/3 等向样本，其余按惯性项衰减 / Inertia scales as h².
            directions[count // 3 :] /= order**2
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        yield from center + radius * directions


def _relative(q):
    """r = x₄ − x₃, ordered as [DC, cos 1, sin 1, ...]."""
    x = q.numpy().reshape(-1, 4)
    return np.delete(x[:, 3] - x[:, 2], 1)


def search(harmonics, count=150, seed=2022, *, weighted=True):
    """每层 count 次试算 / Return (full q, residual in N, hits) per root.

    Set weighted=False for the same initial radii with isotropic directions.
    """
    problem = build(harmonics)
    w = problem.scalar(70 * tau)
    center = _relative(_main_branch(problem))
    residual, jacobian, recover = _condense(problem, w)
    roots, hits = [], []
    for start in _starts(center, count, seed, weighted):
        result = least_squares(residual, start, jac=jacobian, method="lm", max_nfev=150)
        if not np.linalg.norm(result.fun, np.inf) <= 1e-8:
            continue
        q = recover(result.x)
        # 全模型复核 / Reject minima that do not solve the original HB equations.
        error = problem.equilibrium(q, w, False)[0].abs().max().item()
        if not error <= 1e-8:
            continue
        for i, (known, _) in enumerate(roots):
            if (q - known).abs().max().item() < 1e-11:
                hits[i] += 1
                break
        else:
            roots.append((q, error))
            hits.append(1)

    solutions = [(q, err, n) for (q, err), n in zip(roots, hits)]
    return sorted(solutions, key=lambda item: np.linalg.norm(_relative(item[0])[1:3]))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for H in (1, 2, 3, 4, 10):
        # 两条路线独立计算，再核对整组系数 / Compare only after the blind search.
        start = perf_counter()
        solutions = search(H)
        elapsed = perf_counter() - start
        accepted = sum(n for _, _, n in solutions)
        print(f"H={H}, 70 Hz, 3 x 150 starts, {accepted} verified hits in {elapsed:.3f} s")
        finder = CubicSearch(build(H))
        finder.roots(70 * tau)
        timings = []
        for _ in range(11):
            start = perf_counter()
            roots = finder.roots(70 * tau)
            timings.append(perf_counter() - start)
        print(f"  CubicSearch: {len(roots)} roots, median {1e3 * np.median(timings):.2f} ms")
        if len(roots) != len(solutions):
            raise RuntimeError("independent searches returned different root counts")
        for q, error, n in solutions:
            amp = np.linalg.norm(_relative(q)[1:3])
            if min(torch.norm(q - root).item() for root in roots) > 1e-12:
                raise RuntimeError("unmatched multistart root")
            print(f"  |r1|={amp * 1e6:.6f} um   hits={n:3d}   ||R||inf={error:.2e} N")
