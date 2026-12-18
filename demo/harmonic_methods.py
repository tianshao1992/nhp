"""定频混叠与增阶 / Compare collocation, HB derivatives and order refinement."""

from nhp import HarmonicBalance, HarmonicLoad, HBConfig, Model, NewtonSolver
from nhp.forces import Cubic, Gap
from nhp.harmonic import AdaptiveHB, TimeCollocation

OMEGA = 2.0
MODEL = Model(M=1, C=0.2, K=10)
LOAD = HarmonicLoad((0,), sine=2)


def balance(force, order=1, samples=64, derivatives="analytic"):
    config = HBConfig(harmonics=order, samples=samples, derivatives=derivatives)
    return HarmonicBalance(MODEL, LOAD, force, config)


def solve(problem):
    return NewtonSolver(problem, max_err=1e-12).solve_w_X(OMEGA)


def compare_cubic(force):
    print("Cubic     coefficient 2-norm differences             max entry")
    print(" H  Nt   TC-HB(Nt)   TC-HB(64)   AD-analytic(64)    dJ(64)")
    for h in (1, 2, 3, 5):
        # 统一到 Fourier 系数 / Compare the same coordinates, including DC and phase.
        tc = TimeCollocation(MODEL, LOAD, force, harmonics=h)
        q_tc = tc.to_fourier(solve(tc))
        q_min = solve(balance(force, h, tc.Nt))
        analytic = balance(force, h)
        ad = balance(force, h, derivatives="ad")
        q, q_ad = solve(analytic), solve(ad)

        # 固定同一状态比较切线 / Compare both Jacobians at exactly the same q.
        w = analytic.scalar(OMEGA)
        _, j = analytic.equilibrium(q, w, jacobian=True)
        _, j_ad = ad.equilibrium(q, w, jacobian=True)
        print(
            f"{h:2} {tc.Nt:3}   {(q_tc - q_min).norm():.2e}    {(q_tc - q).norm():.2e}"
            f"        {(q_ad - q).norm():.2e}    {(j_ad - j).abs().max():.2e}"
        )


def refine(label, force):
    # 半波反对称解没有偶次项 / H=2 alone can miss a nonzero third harmonic.
    check = AdaptiveHB(orders=(1, 2, 3, 5, 7, 9), rtol=1e-4)
    result = check.solve(balance(force), OMEGA)
    print(f"\n{label:<12} H    ref    residual    change      tolerance   passed")
    for step in result.history[1:]:
        print(
            f"{'':12}{step.harmonics:2}    {step.reference:3}    {step.residual:.2e}"
            f"    {step.change:.2e}    {step.tolerance:.2e}    {step.passed}"
        )
    if not result.converged:
        raise RuntimeError(f"{label} did not pass the order check")


def main():
    cubic = Cubic((0,), k=2)
    compare_cubic(cubic)
    refine("Cubic", cubic)
    # 用闭合区间积分 / Event projection belongs to HB, outside time collocation.
    refine("Gap event", Gap((0,), g=0.1, k=1, integration="event"))


if __name__ == "__main__":
    main()
