# 块 PCG 如何复用上一步的位移

[有限元接口](fem.md) · [块求解器](../nhp/fem/block.py) · [回归算例](../tests/test_block_warm_start.py) · [舍入复核](../nhp/fem/residual.py)

连续加载时，上一工况的位移可以作为下一工况的初值。对同一块固定边界的离散薄膜，冷启动需要 76 步，初始误差只含一个振型时只需 1 步。若初值差得很远，反而需要 116 步。判断能否停止，要问**每一列位移代回当前方程后，还剩多少不平衡力**。

![三阶系统的修正残差与原方程残差，薄膜在六种初值下的迭代步数](figures/block_warm_start.svg)

## 一次修正为何能留下 50% 的不平衡力

考虑三个单位自由度，第二和第三个自由度由刚度 0.5 的弹簧耦合，其余刚度来自对地支承。取

$$
A=\begin{pmatrix}1&0&0\\0&1&-1/2\\0&-1/2&1\end{pmatrix},\qquad
X_\star=\begin{pmatrix}0&0&0\\2&-1&0\\1&-1/2&0\end{pmatrix},\qquad
B=A X_\star .
$$

两列非零载荷成比例，第三列为空。初值只有第一行非零，取 $(2^p,-2^{p-1},0)$。若先构造 $R_0=B-AX_0$，再调用 `block_pcg(solver, R0)` 解 $A U=R_0$，求解器只能按收到的 $R_0$ 判断精度。第一列的原载荷范数为 $1.5$，初始缺陷范数接近 $2^p$。当 $p=27$ 时，修正一步留下约 $0.75$ 的不平衡力，除以初始缺陷为 $5.59\times10^{-9}$，除以当前载荷为 $0.5$。

| $p$ | 外部修正步数 | 修正方程返回值 | 加回初值后的原式残差 | 直接传初值的步数 | 直接传初值的原式残差 |
|---:|---:|---:|---:|---:|---:|
| 25 | 3 | 3.31 × 10⁻²⁴ | 8.28 × 10⁻¹⁷ | 3 | 3.31 × 10⁻¹⁶ |
| 26 | 2 | 5.59 × 10⁻⁹ | 0.25 | 3 | 1.66 × 10⁻¹⁶ |
| 27 | 1 | 5.59 × 10⁻⁹ | 0.50 | 3 | 4.14 × 10⁻¹⁶ |

每格残差取各列相对值的最大值。这里对角全为 1，两种验收量相同。原式残差用 `accurate_residual` 在求解后独立复算，并用有理数逐项核对，末位可能和普通浮点回代稍有不同。双精度、Jacobi 预条件、容差 $10^{-8}$、每次最多 20 步。冷启动三组都是 2 步，最大相对残差 $3.31\times10^{-16}$。这是刻意设置的坏初值，用来分辨分母和验收时机。

~~~python
import numpy as np
from scipy import sparse
from nhp.fem import PCG, accurate_residual, block_pcg

A = sparse.csr_matrix([[1, 0, 0], [0, 1, -0.5], [0, -0.5, 1]])
X = np.array([[0, 0, 0], [2, -1, 0], [1, -0.5, 0]])
B = A @ X
solver = PCG(A)

def check(state):
    r = accurate_residual(A, state, B)
    assert not r[:, -1].any()
    return (np.linalg.norm(r[:, :2], axis=0) / np.linalg.norm(B[:, :2], axis=0)).max()

for p in (25, 26, 27):
    X0 = np.zeros_like(B)
    X0[0] = [2**p, -(2**(p-1)), 0]
    delta = block_pcg(solver, B - A @ X0, rtol=1e-8, maxiter=20)
    ratio = check(X0 + delta.x)
    out = block_pcg(solver, B, x0=X0, rtol=1e-8, maxiter=20)
    print(p, delta.steps, delta.residual.max(), ratio, out.steps, check(out.x))
    assert out.converged and not out.x[:, 2].any()
    if p == 27:
        assert delta.converged and ratio > 0.4
        assert not block_pcg(solver, B, x0=X0, maxiter=1).converged
~~~

## 逐列验收与重启

`x0` 是和 `b` 同形状的有限实数主机数组。每一列用当前自由度顺序和实际位移单位，调用方保留原始数组。省略 `x0`、传入 `None` 或全零块都走原有冷启动路径。提供错误尺寸、复数或非有限初值会在迭代前报错。仅适用于已消除刚体零模态的实对称正定系统。频域复动刚度、奇异约束矩阵和一般不定矩阵需要另选方法。

设 $W=\operatorname{diag}(A)^{-1/2}$。每一列非零载荷 $b_j$ 都要分别满足

$$
r_j=b_j-Ax_j,\qquad
\rho_j=\frac{\lVert r_j\rVert_2}{\lVert b_j\rVert_2}\le\tau,\qquad
\eta_j=\frac{\lVert W r_j\rVert_2}{\lVert W b_j\rVert_2}\le\tau .
$$

`out.residual` 和 `out.scaled_residual` 分别给出这两个数组。零载荷的唯一解为零，初值中对应列会在内部副本上清零，两项残差均记 0。强列和弱列各自归一化。线性相关时，算法仅剔除能量矩阵中相关的搜索方向，仍保留所有载荷的验收记录。

1. 用原始主机 CSR 回代。若指定粗空间 $T$ 且 $T^\mathsf{T} A T=I$，先令 $X_0\gets X_0+T T^\mathsf{T}(B-A X_0)$，保留其他方向的初值。舍入可能影响判断的列用拆分乘积和补偿求和复核。
2. 仅对超限列启动块迭代，单独累计修正量。初始缺陷远大于载荷时，缺陷和内层门槛一起除以同一个按列选取的二次幂，降低能量内积溢出的风险。恢复位移时乘回同一尺度。浮点表示仍有范围限制，出现非有限残差或能量矩阵失效时应检查单位、正定性与初值。
3. 若递推残差接近舍入量级，提前回到原方程。具体地，热启动每一段的两个内层门槛分别以该段对应缺陷范数的 $8\epsilon$ 为下限，其中 $\epsilon$ 为双精度机器精度。这是触发复核的经验值，**最终两项门槛始终使用用户给定的 $\tau$**。
4. 将修正量加到当前位移后再做逐列回代。若仍超限且尚有预算，就从真实残差重启。位移停滞或用尽预算时，未达标的解保留 `converged=False`。多段迭代共享一个 `maxiter`。

### 收紧修正方程容差也会遇到相消

单位阵上取 $b=1$，$x_0=2^{54}$。双精度下 $1-2^{54}$ 舍入成 $-2^{54}$，精确解完手里的修正方程，再加回初值只得到 0。即使把修正容差收紧约 $2^{54}$ 倍，单独求解时返回的残差仍是 0。原方程验收会发现残差为 1，第一次限步返回失败，允许重启后再用一步得到 1。

~~~python
from scipy import sparse
from nhp.fem import PCG, block_pcg

unit = PCG(sparse.eye(1, format="csr"))
for limit in (1, 2):
    out = block_pcg(unit, [[1.0]], x0=[[2.0**54]], maxiter=limit)
    print(out.steps, out.restarts, out.residual, out.converged)
    assert out.converged == (limit == 2)
    assert out.x[0, 0] == limit - 1
~~~

### 两种残差各自会漏掉什么

取 $A=\operatorname{diag}(2^{64},1)$。每个工况只让一个自由度存在误差，初始缺陷直接手算。两个工况都需要继续修正，Jacobi 预条件下各一步达到精确解。

| 载荷 $b$ | 初值 $x_0$ | 原始比值 $\rho$ | 加权比值 $\eta$ | 容差 $10^{-8}$ 下需修正的依据 |
|---|---|---:|---:|---|
| $(2^{32},1)$ | $(2^{-32},0)$ | 2.33 × 10⁻¹⁰ | 0.707 | 加权比值超限 |
| $(1,1)$ | $(0,1)$ | 0.707 | 2.33 × 10⁻¹⁰ | 原始比值超限 |

整块合并也会掩盖弱列。沿用三阶矩阵，让真解四列分别为 $2^{27}e_1$、$v=(0,2,1)^\mathsf{T}$、$-2^{-35}v$ 和零。冷启动限一步，整体 Frobenius 残差比为 $5.59\times10^{-9}$，弱列相对残差约为 0.5，求解器正确拒绝。预算两步时所有列都达标。

## 固定边界薄膜的工作量

在 $32\times32$ 个内部节点上用五点差分，取 $L$ 为主对角 2、相邻对角 −1 的三对角矩阵，$A=I\otimes L+L\otimes I$，共 1,024 阶、4,992 个非零元。制造四列位移，分别乘 $1,2^{-35},-2,0$，再计算载荷。所有初值共用同一组方程，单一模态误差选最低正弦振型。因为对角是常数，Jacobi 预条件下这个误差仅需一个搜索方向。

| 初值 | 步数 / 重启 | 最大原式残差比 | 最大相对位移误差 | 求解中位数 ms [最小, 最大] |
|---|---:|---:|---:|---:|
| 省略 | 76 / 0 | 9.74 × 10⁻⁹ | 7.67 × 10⁻⁸ | 16.32 [15.79, 16.78] |
| 全零 | 76 / 0 | 9.74 × 10⁻⁹ | 7.67 × 10⁻⁸ | 16.10 [15.88, 23.06] |
| 精确解 | 0 / 0 | 0 | 0 | 0.42 [0.38, 0.46] |
| 单一模态差 | 1 / 0 | 1.76 × 10⁻¹⁴ | 1.63 × 10⁻¹⁴ | 0.96 [0.91, 1.07] |
| 随机扰动乘 $2^{-10}$ | 54 / 0 | 9.95 × 10⁻⁹ | 1.79 × 10⁻⁷ | 12.04 [11.51, 12.20] |
| 同一扰动乘 $2^{27}$ | 116 / 1 | 9.79 × 10⁻⁹ | 2.25 × 10⁻⁷ | 32.26 [31.49, 43.27] |

Windows，Core Ultra 9 290HX Plus，一个逻辑核，数值线程 1，Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1。每种先预热一次，六轮循环轮换起始工况，每种各六次。表中计时仅含 `block_pcg` 调用，包括内部回代与重启，不含组装、构造预条件器、准备初值和外部误差复核。残差在计时外另用 `accurate_residual` 复算，位移误差按每一非零列计算 $\lVert x_j-x_{\star j}\rVert_2/\lVert x_{\star j}\rVert_2$。零列另查精确为零。每列加权比值等于原始比值。显式全零和省略初值的解逐位相同，两组计时范围重叠。

初值需要主机副本，四列双精度在本例占 32 KiB。零步仍要回代。另测一次 `tracemalloc`，冷启动记录的峰值约 268 KiB，大扰动约 466 KiB，仅计可追踪分配。耗时会受主机负载影响，不能据此推断大矩阵、其他预条件器或 GPU 的速度。

~~~python
from time import perf_counter_ns
import numpy as np
from scipy import sparse
from nhp.fem import PCG, accurate_residual, block_pcg

n = 32
L = sparse.diags([-1., 2., -1.], [-1, 0, 1], shape=(n, n), format="csr")
A = sparse.kronsum(L, L, format="csr")
solver = PCG(A)
rng = np.random.default_rng(41)
scale = np.array([1., 2.**-35, -2., 0.])
X = rng.integers(-4, 5, (n*n, 4)) * scale
B = A @ X
noise = rng.integers(-4, 5, X.shape) * scale
v = np.sin(np.pi * np.arange(1, n+1) / (n+1))
phi = np.outer(v, v).reshape(-1, 1)
guesses = [None, 0*X, X, X-phi*scale, X+2.**-10*noise, X+2.**27*noise]

def solve(i):
    kw = {} if i == 0 else {"x0": guesses[i]}
    return block_pcg(solver, B, rtol=1e-8, maxiter=512, **kw)

def worst(V, ref):
    assert not V[:, -1].any()
    return (np.linalg.norm(V[:, :-1], axis=0) / np.linalg.norm(ref[:, :-1], axis=0)).max()

for i in range(6):
    assert solve(i).converged
ms = np.empty((6, 6))
for k in range(6):
    for j in range(6):
        i = (k+j) % 6
        t = perf_counter_ns()
        out = solve(i)
        ms[k, i] = (perf_counter_ns()-t) / 1e6
        r = worst(accurate_residual(A, out.x, B), B)
        assert out.converged and r <= 1e-8
        if k == 0:
            print(i, out.steps, out.restarts, r, worst(out.x-X, X))
print(np.median(ms, axis=0), ms.min(axis=0), ms.max(axis=0))
~~~

## 两种残差都通过，位移就可靠吗

还要看柔软方向。取 $A$ 的两个对角元为 1，非对角元为 $2^{-28}-1$。同向位移 $(1,1)$ 的刚度只有 $2^{-28}$。第一列真解 $(2,0)$，初值取反向振型 $(1,-1)$。另两列为反号和 $2^{-32}$ 倍的同一工况，末列为零。取 $\tau=10^{-8}$ 时，初始两种残差比都只有 $1.86\times10^{-9}$，直接被接受，平均位移却从目标 1 变成 0，相对解误差达 70.7%。已知柔软方向并传给 `PCG(coarse=...)` 时，本例初始粗校正将平均位移恢复至 1，相对解误差降至 $1.11\times10^{-16}$。两者记录的块迭代步数都为 0，粗空间需要额外构造和投影。

~~~python
import numpy as np
from scipy import sparse
from nhp.fem import PCG, block_pcg

c = 2.**-28 - 1
A = sparse.csr_matrix([[1., c], [c, 1.]])
scale = np.array([1., -1., 2.**-32, 0.])
X = np.array([[2.], [0.]]) * scale
X0 = np.array([[1.], [-1.]]) * scale
for basis in (None, [1., 1.]):
    out = block_pcg(PCG(A, coarse=basis), A @ X, x0=X0)
    print(out.steps, out.residual[0], out.x[:, 0].mean())
    assert out.converged and out.steps == 0
    assert abs(out.x[:, 0].mean() - (0 if basis is None else 1)) < 1e-12
~~~

在真实结构上，还应按用途核查目标位移、柔度或内力。上述对照只检验给定离散方程、指定初值和浮点运算，不覆盖网格收敛、材料参数或非线性解支稳定性。复核入口如下。

~~~bash
python -m unittest tests.test_block_warm_start tests.test_block_pcg tests.test_pcg tests.test_residual
~~~
