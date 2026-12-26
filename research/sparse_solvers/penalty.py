"""单个闭合弹簧 / Force recovery for a rank-one penalty on a symmetric grid."""

from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from nhp.tools.Results import write_csv
from research.sparse_solvers.solvers import backend
from research.sparse_solvers.systems import grid


def sweep(methods, side=100):
    """Check forces independently of the timing study. A0 x + v f = b."""
    a = grid(side).a
    i = (side // 2) * side + side // 2 - 1
    v = np.zeros(a.shape[0])
    v[i : i + 2] = [1.0, -1.0]
    b = np.ones_like(v) + v
    uv = sparse.csr_matrix(v)
    pair = uv.T @ uv
    # 界面柔度只算一次 / Solve a two-column load panel before increasing k.
    u, w = splu(a.tocsc()).solve(np.column_stack([b, v])).T
    norm = np.linalg.norm
    for k in 10.0 ** np.arange(0, 15, 2):
        exact_force = (v @ u) / (1 / k + v @ w)
        ref = u - w * exact_force
        if norm(a @ ref + v * exact_force - b) > 1e-10:
            raise ArithmeticError("Invalid condensed equilibrium")
        matrix = (a + k * pair).tocsr()
        matrix.sort_indices()
        for name in methods:
            with backend(matrix, 1, name) as (solve, direct):
                x, steps = (solve(b), 0) if direct else solve(b, 1e-10, 1500)
            # 借基础结构反力投影恢复接触力，不对两个近等位移之差乘大数。
            # Balance is a diagnostic, never a replacement for constitutive checks.
            f = k * (v @ x)
            balanced = v @ (b - a @ x) / (v @ v)
            yield dict(
                stiffness=k,
                method=name,
                steps=steps,
                reference=exact_force,
                residual=norm(matrix @ x - b) / norm(b),
                forward=norm(x - ref) / norm(ref),
                force_error=abs(f / exact_force - 1),
                balance_error=abs(balanced / exact_force - 1),
                separated=norm(a @ x + v * f - b) / norm(b),
            )


if __name__ == "__main__":
    import sys

    data = list(sweep(sys.argv[1:] or ["CPU-CG", "CPU-J", "SuperLU"]))
    write_csv(Path(__file__).parent / "results" / "penalty.csv", data)
