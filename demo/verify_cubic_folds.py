"""独立核验 Wang 等 §4.1 的一阶谐波折点 / Exact H=1 fold count with SymPy.

Run `python demo/verify_cubic_folds.py`. Table 1 is entered as integers so the
check is independent of both the numerical solver and its frequency mesh.
"""

import sympy as sp


def fold_frequencies():
    """Return the positive discriminant root count and isolated frequencies in Hz."""
    # s = iω/100, p = (ω/100)², u = |r₁|² (µm²), r = x₄ − x₃.
    s, p, u = sp.symbols("s p u")
    masses = sp.Matrix([50, 200, 100, 10])
    b = sp.Matrix([0, 0, -1, 1])
    K = 10**7 * sp.Matrix([[14, -8, 0, 0], [-8, 9, -1, 0], [0, -1, 1, 0], [0, 0, 0, 0]])
    C = K / 5000 + 500 * b * b.T
    D = K + (100 * s) * C + (100 * s) ** 2 * sp.diag(*masses)
    alpha = 15 * 10**14

    # 消去线性自由度 / Condense with adj(D). The base phase cancels in |A|².
    P, adj = D.det(), D.adjugate()
    A = 10**6 * (b.T * adj * masses)[0]
    B = sp.Rational(3 * alpha, 4 * 10**12) * (b.T * adj * b)[0]

    def power(z):
        return (z * z.subs(s, -s)).expand().subs(s**2, -p)

    # 排除极点、零激励和降阶 / Exclude poles, zero forcing and degree loss.
    for name, z in [("det D", P), ("A", A), ("B", B)]:
        poly = sp.Poly(power(z), p)
        # count_roots includes p=0, where mass 4 is free in the linear system.
        if poly.is_zero or poly.count_roots(0, sp.oo) > int(poly.eval(0) == 0):
            raise ArithmeticError(f"Cannot exclude a positive-frequency zero of {name}")

    # 直流平衡 r₀(r₀² + 3u/2) = 0. Every real root of T must have u > 0.
    T = u * power(P + u * B) - power(A)
    cubic = sp.Poly(T, u, p).primitive()[1].as_expr()
    disc = sp.Poly(sp.discriminant(cubic, u), p)
    if disc.eval(0) >= 0 or not disc.is_sqf:
        raise ArithmeticError("Expected one initial solution and simple fold crossings")

    count = disc.count_roots(0, sp.oo)
    intervals = disc.intervals(inf=0, eps=sp.Rational(1, 10**12))
    if len(intervals) != count:
        raise ArithmeticError("Root isolation and exact root count disagree")
    hz = tuple(float(100 * sp.sqrt((a + b) / 2) / (2 * sp.pi)) for (a, b), _ in intervals)
    return count, hz


if __name__ == "__main__":
    count, hz = fold_frequencies()
    print(f"H=1, positive discriminant roots: {count}")
    print("Fold frequencies (Hz):", ", ".join(f"{f:.10f}" for f in hz))
    print("Solutions between folds:", " -> ".join(str(1 + 2 * (i % 2)) for i in range(count + 1)))
