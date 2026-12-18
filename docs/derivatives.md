# 解析微分与自动微分的精度和速度

[首页](../README.md) · [算例入口](../demo/compare_derivatives.py) · [核验代码](../nhp/tools/DerivativeCheck.py) · [汇总 CSV](../demo/results/reference/derivatives/summary.csv) · [逐次计时](../demo/results/reference/derivatives/timings.csv)

**批量扫参时，先按力律选后端。** 本轮实测中，立方弹簧、单侧间隙和三种 Jenkins 摩擦工况用手推解析微分更快。二维转子碰摩在 4096 点采样下用自动微分更快。七组的 Newton 迭代次数逐组相同。若开发新力律，可先用自动微分验证，再决定是否手推切线。

> 图、表和计时 CSV 来自 2026-12-17 的本机计算。第 4 节的高精度积分已通过当前 `nhp` 接口复核。第 5 节给出重新计时的命令。

![七个工况的同点微分相对差、切线和 Newton 耗时](../demo/results/reference/derivatives/comparison.png)

## 从 Petrov 的积分端点到 PyTorch 的导数

[Petrov 与 Ewins 的接触元件](https://doi.org/10.1115/1.1539868)先划分分离、粘着和滑移区间，在各段上投影力并建立切线。设 $p$ 是待求导的一个 Fourier 系数或力元参数，$G(\theta_j,p)=0$ 给出正则切换事件，且 $G_\theta\ne 0$。对每段积分应用 Leibniz 法则，

$$
\theta_{j,p}=-G_p/G_\theta,\qquad
\frac{d}{dp}\int_{a(p)}^{b(p)} f(\theta,p)\,d\theta
=\int_a^b f_p\,d\theta+f(b,p)b_p-f(a,p)a_p.
$$

这里的 $f$ 已包含 Fourier 测试函数。**如何把第一式带进第二式**，是两种实现的分界。

| 步骤 | 手动解析微分 `analytic` | 自动微分 `ad` |
| --- | --- | --- |
| 单侧间隙 | 用接触区间矩 $W$ 得到 $F_q=kW$，再由端点移动计算 $D_vW$ | 先定位实根，在计算图中做两次 Newton 修正，再积分可微 Fourier 矩 |
| Jenkins 摩擦 | 明确递推事件相位、粘着偏置和滑移边界的方向导数 | 将事件根接入计算图，让偏置与区间投影随端点传递导数 |
| 平衡求解 | 两种后端都将力与切线交给同一个 Newton 求解器 | 只对局部力投影求导，响应灵敏度仍由隐式线性系统求得 |

**为什么代码里要减去 `detach()`？** 先在图外求出根 $\theta_*$，以下是[摩擦实现](../nhp/forces/auto/friction.py)在正则事件处的等价简写。`G` 与 `G_theta` 都使用当前系数和滑移历史。

```python
theta = q.new_tensor(theta_star)
for _ in range(2):
    error = G(theta, q)
    theta = theta - (error - error.detach()) / G_theta(theta, q)
```

`error - error.detach()` 的数值为零，反向传播时保留 `error` 的导数。第一次从常量根恢复隐式一阶导，第二次使前一次得到的相位变化进入二阶链式法则。其前提是根已定位准确、$G_\theta\ne 0$ 且事件次序不变。该写法是本库对事件积分的 PyTorch 实现。论文方法、代码实现与附加经验判据见[文献导读](petrov.md)。

一个容易忽略的例子是连续间隙弹簧。在接触边界力为零，所以求一阶导时端点项消失。对切线再求导时，弹簧刚度在边界跳变，端点项又会出现。[实验 07](notebooks/07_event_derivatives.ipynb) 将闭式解、两个事件后端和等距采样放在同一工作点比较。精确擦边或粘滑状态重排时，经典二阶导未必存在，见[实验 06](notebooks/06_nonsmooth_resonance.ipynb)。

## 1. 比什么

[算例](../demo/compare_derivatives.py)用 `Model(K=..., C=..., M=...)` 定义结构，`fl` 给出外激励，`fn` 给出非线性力。`HBConfig(harmonics=H, samples=nt, derivatives=...)` 控制截断、采样和微分。保持力律及其 `integration` 选项不变，只切换 `derivatives="analytic"` 或 `"ad"`。

对同一个离散方程 $R(q,\omega)=A(\omega)q+F_N(q)-F_E(\omega)=0$，两套后端各自从线性解启动，比较得到的 $q$。再固定解析后端的收敛解，让两套后端在**完全相同的系数**上计算

$$
J=\frac{\partial F_N}{\partial q},\qquad
D_vJ=\left.\frac{d}{dt}J(q+tv)\right|_{t=0},\qquad
E(X,Y)=\frac{\|X-Y\|_F}{\max(\|X\|_F,\|Y\|_F)}.
$$

这里的 $J$ 是非线性力切线，平衡切线还要加 $A$。方向 $v$ 由 $\cos(0.71i)$ 组成，直流正弦占位置零后归一化。$D_vJ$ 检查一条二阶方向。两个量都为零时约定 $E=0$。求解与投影都使用双精度，Newton 的缩放残差容差为 $10^{-11}$，最多 30 次迭代。

- [解析微分](../nhp/forces/analytic/projection.py) 直接装配局部导数。例如[采样立方力](../nhp/forces/analytic/cubic.py)的 $J=P\,\mathrm{diag}(3kx^2)B$，其中 $B$ 重构位移，$P$ 投影力。
- [自动微分](../nhp/forces/auto/projection.py) 对力的投影过程反向求导，使用成组的单位向量计算 Jacobian。[间隙事件积分](../nhp/forces/auto/gap.py)在正则交点保留 $d\theta_*/dq=-G_q/G_\theta$。
- 中心差分逐列使用 $[F_N(q+h e_i)-F_N(q-h e_i)]/(2h)$，只调用自动微分后端的力值路径，独立于导数接口。它与 AD 共用力值计算，仍有步长和舍入误差。

## 2. 同点精度

列中的 $E$ 均为两套后端的相对差。$H$ 是最高谐波阶数。除立方弹簧和转子碰摩使用采样外，其余均使用事件积分，$N_t$ 用于重构时程。频率单位为 rad/s。

| 工况 | $\omega$ | $H/N_t$ | 迭代 | $E(q)$ | $E(J)$ | $E(D_vJ)$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 立方弹簧 $k=10$ | 11 | 7/2048 | 5 | 1.12e−15 | 4.65e−16 | 3.54e−16 |
| 间隙 $k=10$ | 6.5 | 4/1024 | 5 | 2.42e−16 | 6.98e−16 | 2.20e−15 |
| 间隙 $k=10^8$ | 5.5 | 4/1024 | 11 | 1.69e−13 | 6.65e−10 | 6.61e−10 |
| 恒预载粘滑 | 8 | 4/1024 | 5 | 1.62e−16 | 1.06e−15 | 3.39e−15 |
| 周期法向力与分离 | 6 | 4/1024 | 5 | 2.10e−16 | 6.98e−15 | 1.51e−13 |
| 切法向耦合摩擦 | 11 | 6/512 | 6 | 5.04e−16 | 4.00e−15 | 3.11e−13 |
| 二维转子碰摩 | 180 | 6/4096 | 6 | 1.50e−16 | 1.97e−15 | 2.14e−15 |

**大刚度要同时看相对差和绝对差。** $k=10^8$ 时，$J$ 最大元素绝对差为 $3.69\times10^{-5}$，$D_vJ$ 最大元素绝对差达 9.70。后者的相对差仍只有 $6.61\times10^{-10}$。接近擦边时二阶量可能非常大，不能只据相对差判断峰值曲率是否可靠。两个后端接近也不能排除共同的积分误差。

## 3. 相同工作量下的速度

单位为 **ms**。每个单元格依次为 **解析 / 自动**，中心差分列只列组装一次完整差分 Jacobian 的耗时。最后一列为 Newton 耗时之比 $t_{\mathrm{AD}}/t_{\mathrm{解析}}$，大于 1 表示解析更快。

| 工况 | $F_N+J$ | $F_N+J+D_vJ$ | 中心差分 | 完整 Newton | 耗时比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 立方弹簧 | 0.50 / 2.39 | 0.83 / 97.33 | 11.62 | 6.31 / 17.45 | 2.76 |
| 间隙 $k=10$ | 1.07 / 4.75 | 1.22 / 23.27 | 27.60 | 12.35 / 38.10 | 3.09 |
| 间隙 $k=10^8$ | 0.95 / 3.84 | 1.18 / 20.34 | 21.46 | 23.13 / 64.70 | 2.80 |
| 恒预载粘滑 | 1.78 / 9.91 | 2.42 / 49.50 | 79.84 | 23.11 / 84.48 | 3.66 |
| 周期法向力与分离 | 2.33 / 10.28 | 2.72 / 40.37 | 81.70 | 29.19 / 88.38 | 3.03 |
| 切法向耦合摩擦 | 1.88 / 19.94 | 2.71 / 305.04 | 241.93 | 25.82 / 154.51 | 5.98 |
| 二维转子碰摩 | 37.24 / 14.48 | 70.13 / 1572.36 | 50.15 | 220.91 / 78.33 | 0.35 |

投影包含 `process(q)`、局部力计算和矩阵装配，每次刷新缓存。完整 Newton 从线性初值开始，含残差、切线、线搜索和线性求解，排除建模、绘图和写盘。中心差分在 $h=10^{-6}\|q\|_2$ 下调用 $2\dim(q)$ 次力值路径，含其计算图开销。各列独立计时，不能相加。

**为什么转子碰摩的结论不同？** 当前[采样解析实现](../nhp/forces/analytic/sampled.py) 显式装配所有采样点上的局部导数并收缩 Fourier 基，AD 路径使用 FFT 和批量反向求导。这个工况的一阶切线和定频求解用 AD 更快，但完整 $D_vJ$ 仍是解析更快。实际[共振峰校正](../nhp/harmonic/derivatives.py) 只需二阶导数收缩，不能把表中整块 $D_vJ$ 的耗时比套到寻峰过程上。

## 4. 高刚度时如何判断哪一套更准

选 $k=10^8$、$\omega=5.5$。收敛波形的最大穿透量约 $1.99\times10^{-6}$，接触相位宽度约 $0.001263$ rad。1024 点均匀采样在这个工作点漏掉接触。事件积分仍能给出非零力。

| 差分步长 | 解析与差分的相对差 | AD 与差分的相对差 |
| --- | ---: | ---: |
| $10^{-6}\|q\|_2\approx10^{-5}$ | 6.52e−2 | 6.52e−2 |
| $10^{-9}\|q\|_2\approx10^{-8}$ | 8.57e−7 | 8.57e−7 |

第一档步长比穿透量还大，部分扰动会消除整个接触窗。第二档改善了这里的近似，但立方弹簧在同样缩步后，差分相对差从 $2.67\times10^{-11}$ 增至 $4.40\times10^{-8}$。差分步长应按工况检查。

**独立复核。** 对固定的双精度 $q$，用高精度求根和 Gauss–Legendre 积分重新计算单侧间隙的切线。记 $b=(1,0,\cos\theta,\sin\theta,\dots)^T$，$W=\mathrm{diag}(1/(2\pi),0,1/\pi,\dots)$。边界处接触力为零，所以一阶导数为

$$
J_{\mathrm{ref}}=k W\int_{\theta_a}^{\theta_b}b(\theta)b(\theta)^T\,d\theta.
$$

用当前 `nhp` 接口复算时，50 位精度 16 点和 80 位精度 32 点的积分结果转为双精度后逐项相同。相对参考值，解析误差 **3.78e−10**，AD 误差 **5.57e−10**。这个结论只覆盖当前工作点的 $J$，未验证连续系统的谐波截断误差。

<details>
<summary>复算高精度参考值（mpmath 1.3.0）</summary>

在仓库根目录运行。如缺少高精度库，先执行 `python -m pip install mpmath==1.3.0`。`harmonics=H` 表示最高阶数，直流另计，因此重构用 `range(H + 1)`。脚本检查同一波形下 1024 个采样点的力都为零，而事件投影的直流力为正。

```python
from copy import deepcopy

import mpmath as mp
import torch

from demo.compare_derivatives import cases
from nhp import HarmonicBalance, HBConfig, NewtonSolver

_, model, fl, gap, w, H, nt = next(case for case in cases() if case[0] == "Gap 1e+08")


def make_problem(backend):
    config = HBConfig(harmonics=H, samples=nt, derivatives=backend)
    return HarmonicBalance(model, fl, deepcopy(gap), config)


analytic = make_problem("analytic")
q = NewtonSolver(analytic, max_iter=30, max_err=1e-11).solve_w_X(w)


def reference(digits, order):
    with mp.workdps(digits):
        x = mp.matrix(q[0].tolist())

        def basis(t):
            return mp.matrix([f(h * t) for h in range(H + 1) for f in (mp.cos, mp.sin)])

        def penetration(t):
            return mp.fdot(basis(t), x) - gap.g

        # 这两对初值只用于当前工况的单个接触窗。
        a = mp.findroot(penetration, (1.791, 1.792))
        b = mp.findroot(penetration, (1.793, 1.794))
        assert a < b and penetration((a + b) / 2) > 0
        peak = mp.findroot(lambda t: mp.diff(penetration, t), (a + b) / 2)
        assert a < peak < b
        print("width", float(b - a), "penetration", float(penetration(peak)))

        weights = mp.diag([1 / (2 * mp.pi), 0] + [1 / mp.pi] * (q.numel() - 2))
        nodes, factors = mp.gauss_quadrature(order, "legendre")
        jac = mp.zeros(q.numel())
        for z, weight in zip(nodes, factors):
            v = basis((a + b) / 2 + z * (b - a) / 2)
            jac += weight * (v * v.T)
        jac = gap.k * (b - a) / 2 * weights * jac
        return torch.tensor(jac.tolist(), dtype=q.dtype)


ref = reference(50, 16)
assert torch.equal(ref, reference(80, 32))
for problem in (analytic, make_problem("ad")):
    aft = problem.aft
    aft.process(q)
    assert aft.f_time.abs().max().item() == 0 and aft.get_vector()[0, 0].item() > 0
    error = (aft.get_jacobian()[0].detach() - ref).norm() / ref.norm()
    print(problem.config.derivatives, error.item())
```

</details>

## 5. 复跑

在安装好 [依赖](../requirements.txt) 的 Python 3.11 环境中，从仓库根目录执行。默认生成 `demo/results/compare_derivatives/summary.csv`、`timings.csv` 和 `comparison.png`。`--repeat` 控制每个阶段每种实现的计时次数。要保留已有输出，可用 `--output` 指定新目录。

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -m demo.compare_derivatives --repeat 11 --no-show
```

本次计时环境为 Intel Core Ultra 9 290HX Plus、Python 3.11.18、PyTorch 2.13.0 CPU、NumPy 2.4.6、SciPy 1.17.1。每个阶段预热两轮，两条后端交替先后顺序，表中报告 11 次墙钟时间的中位数。不同硬件、线程、截断阶数和接触状态会改变耗时。要比较整条频响曲线，可按[批量对照说明](examples.md)运行两个后端。
