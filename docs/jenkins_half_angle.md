# 滑移方向转过半圈，怎样快速复核叶冠接触力？

[半角法实验](../nhp/forces/jenkins_half_angle.py) · [连续角度基准](jenkins_open.md) · [切线与端点误差](jenkins_open_tangent.md) · [回归测试](../tests/test_jenkins_half_angle.py)

叶冠在一个周期内可能先粘着、再滑移、随后分离。在滑移阶段，摩擦圆给出了切力的大小，剩下的未知量是方向。若要复核成批频响点，逐步积分方向角会反复计算基函数和事件函数。这里用一个二分量线性方程传递方向，考察同样的接触假设下能节省多少时间。

这是 NHP 中的独立数值实验。原有自适应角度 ODE 继续作为默认连续参考。两者共用法向零点、粘着判定、全周期射击和 Fourier 约定，本页只比较**固定输入位移下的连续力投影**。它不能独立验证这些共用步骤，也没有给出灵敏度或整机平衡的加速比。

## 1. 从滑移角到半角向量

沿用[开闭弧的定义](jenkins_open.md)，令 $T=R u$、$u=(\cos\phi,\sin\phi)^\mathsf T$，摩擦半径 $R=\mu N>0$，$E=(E_1,E_2)^\mathsf T$ 为双切向弹簧试算力。撇号表示对物理相位 $\theta$ 求导。持续贴合时用 $z=\theta$，发生分离时沿闭合弧 $[a,b]$ 用 $z=\log[(\theta-a)/(b-\theta)]$。记 $J=d\theta/dz$，则

$$
\frac{d\phi}{dz}=-a_1\sin\phi+a_2\cos\phi,
\qquad a=\frac{J}{R}E'.
$$

取非零向量 $v=\rho(\cos(\phi/2),\sin(\phi/2))^\mathsf T$，令

$$
\frac{dv}{dz}=A v,\qquad
A=\frac12\begin{bmatrix}a_1&a_2\\a_2&-a_1\end{bmatrix},\qquad
u=\frac{1}{v_1^2+v_2^2}
\begin{bmatrix}v_1^2-v_2^2\\2v_1v_2\end{bmatrix}.
$$

把向量方程投影到 $v$ 的垂向，得到原来的角速度方程。径向投影给出 $2\,d\log\rho/dz=a^\mathsf T u$。所以 $v$ 和 $-v$ 表示同一方向，跨过 $\phi=\pi$ 时不必计算发散的 $\tan(\phi/2)$。入口使用绝对值较大的半角分量，正、反单向滑移均可精确表示。每个小步结束把 $v$ 归一化，防止沿载荷方向持续增长。

全程贴合时，摩擦记忆需要周期射击。令滑移率 $\lambda=u^\mathsf T E'-R'$，用每步归一化前的模长累积增长量，则

$$
L=\int_{\theta_s}^{\theta_e}\frac{\lambda}{R}\,d\theta
=2\log\frac{\rho_e}{\rho_s}-\log\frac{R_e}{R_s}.
$$

原射击算法需要的衰减因子为 $\exp(-L)$。如果直接丢掉全部模长，力的方向仍能计算，射击导数却会错误。发生分离时记忆由重接条件重置，无需把零半径带入这个对数。

## 2. 一段滑移如何积分

在每个小步上使用 12 个 Gauss 节点。以 $h$ 为半步宽，$P_{ij}$ 为从 $-1$ 到第 $i$ 个节点对第 $j$ 个 Lagrange 基函数的积分。求解两列基向量的传递矩阵

$$
Y_i=I+h\sum_{j=1}^{12} P_{ij} A_jY_j,\qquad
G=I+h\sum_{j=1}^{12}w_j A_jY_j .
$$

各步的 $24\times24$ 方程相互独立，按每批最多 256 步求解。然后沿时间顺序推进 $v_{\mathrm{out}}=Gv_{\mathrm{in}}$。节点处的半角向量由 $Y_i v_{\mathrm{in}}$ 恢复。提前构造传递矩阵会增加临时存储，若滑移刚开始就结束，大部分预计算也会被丢弃。

在节点和各步右端计算 $\lambda$。第一次检测到负值时，用该步的左端和 12 个节点构造 12 次插值多项式，在变号段内用 Brent 法求 $\lambda=0$，再把最后一小步的 Gauss 求积区间截到真实释放点。后续粘着区间沿用原来的区间矩。若忽略最后这次截短，事件定位虽已正确，投影仍会混入下一段的力。

## 3. 反例与局部细分

上式是线性方程，系数仍会很大。尤其当 $N$ 在**闭合弧内部**出现很小的正极小值时，对数坐标只帮助了弧的两端。实现按节点估计

$$
C=\Delta z\max_i\frac{J_i}{R_i}\left(\|E'_i\|+|R'_i|\right).
$$

若 $C>2.5$，该步局部细分为 $\lceil C/2.5\rceil$ 份，一轮最多分 16 份。每次细分后重新检查，最多检查 5 轮。单段超过 16,384 步、仍欠分辨、法向擦边或无法构造释放点区间时，抛出 ReferenceError。阈值是当前实验的数值保护。有限的检查点仍可能漏掉极短的反复切换。

为单独检验这项操作，取 $\mu=1$、$P=0$、$u=(\cos2\theta,\sin2\theta)^\mathsf T$，构造 $E=Nu-\ell u_\perp/2$，从而在 $[0,\pi]$ 上有已知解 $T=Nu$、$\lambda=\ell$。对已知切力用独立向量求积投影。下表的两列只切换局部细分，panels 为 64、rtol 为 $10^{-10}$，误差为所有实 Fourier 力系数的最大绝对差。

| 法向力与滑移率 | 关闭局部细分，N | 采用局部细分，N |
|---|---:|---:|
| $N=\sin\theta,\ \ell=1000$ | $2.23\times10^{-2}$ | $5.55\times10^{-14}$ 以内 |
| $N=\sin\theta(10^{-4}+\cos^2\theta),\ \ell=0.1$ | $3.01\times10^{-7}$ | $2.02\times10^{-14}$ 以内 |
| $N=\sin\theta(10^{-8}+\cos^2\theta),\ \ell=0.001$ | $3.62\times10^{-10}$ | $2.02\times10^{-14}$ 以内 |
| $N=\sin\theta(10^{-8}+\cos^2\theta),\ \ell=0.1$ | $1.97\times10^{-7}$ | 达到检查上限，拒绝返回 |

最后一行仍然有解析解。这是实验积分器当前的适用边界，不能解释为物理解不存在。局部细分可显著改善相同初始网格的精度，但它没有提供全局误差保证。接近边界时应回到直接角度积分，并和解析轨道、加密网格及相位平移交叉检查。

## 4. 同一 H8 叶冠上的计时

使用[原始 H8 叶冠](shroud_patches.md)，EO4、2800 Hz、H3、16 对节点，$k_n=0.22$ N/µm、$k_t=0.10$ N/µm、$\mu=0.30$，每个预载先用 128 个返回间隔独立求解平衡。固定所得复位移，两种积分器都计算全部 16 个节点，比较乘面积份额前的力系数及乘面积份额后的周期功。

| 预载 N | 曾分离点 | 功 µJ | 最大力差 N | 角度 ODE 中位数 s | 半角中位数 s | 中位数比 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.080 | 16 | 0.736769 | $6.59\times10^{-14}$ | 4.605 | 0.431 | 10.69 |
| 0.105 | 4 | 0.950394 | $4.60\times10^{-14}$ | 4.313 | 0.678 | 6.37 |
| 0.120 | 0 | 1.086567 | $4.12\times10^{-14}$ | 3.327 | 0.621 | 5.36 |
| 3.000 | 0 | 18.956280 | $7.36\times10^{-16}$ | 1.160 | 0.636 | 1.82 |

所有工况的滑移标记一致。前三组将半角初始网格 panels 从 64 提至 128 和 192，各自相对 64 的最大力系数差均小于 $3.5\times10^{-16}$ N。两种方法共享起始条件和端点截断，这个差值只反映所做的网格加密。两种算法的一致性也不能证明 H3 已收敛。

Windows，Core Ultra 9 290HX Plus，Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1。OMP、MKL 和 OpenBLAS 线程环境变量为 1，低优先级进程，存在并发负载。先以 $\ell=0.01$ 的已知轨道预热，交替先后顺序测三轮。各比值由未舍入中位数计算。仅计连续力投影，排除装配、求平衡和后处理。短滑移或几乎全粘着时收益会下降，另一次不同固定轨迹的 3 N 检查中，三轮中位数比曾降到 0.86。因此仍将此方法作为可选实验。

## 5. 复算

安装可选有限元依赖并准备[公开网格](../papers/README.md)。无需网格的独立核验也收录在测试中。

~~~python
from math import tau
from time import perf_counter
import numpy as np
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_open import reference
from nhp.forces.jenkins_half_angle import project
from nhp.harmonic.jenkins import pairs, phasors
from papers.shroud import sectors, surface
from tests.test_jenkins_open import manufactured

trial = manufactured(1, 2, 0.01)[0][None]
for evaluate in (reference, project):
    evaluate(trial, Law(1, 1, 0, 1))

frames, area, face = sectors(1)
maps = [frames[h % 2].direct(tau * 2800 * h) for h in range(4)]
model = surface(face, area, 0)
for P in (0.08, 0.105, 0.12, 3.0):
    law = Law(0.22, 0.10, P, 0.30, 128)
    x = model.solve(maps, law).displacement
    q = pairs(x.reshape(4, -1)) * np.array([law.kn, law.kt, law.kt])[:, None]
    outputs = {}
    times = {reference: [], project: []}
    for order in [(reference, project), (project, reference), (reference, project)]:
        for evaluate in order:
            start = perf_counter()
            outputs[evaluate] = evaluate(q, law)
            times[evaluate].append(perf_counter() - start)
    force, opened, slipped, defect = outputs[project]
    np.testing.assert_array_equal(slipped, outputs[reference][2])
    error = np.max(abs(force - outputs[reference][0]))
    product = phasors(force * area[:, None, None])[:, :, 1:] * x[:, :, 1:].conj()
    work = np.pi * np.arange(4) @ product.imag.sum(axis=(1, 2))
    print(P, sum(opened > 0), work, error, np.median(times[reference]) / np.median(times[project]))
~~~

~~~bash
python -m unittest tests.test_jenkins_half_angle tests.test_jenkins_open
~~~

接口沿用原始三行实 Fourier 系数输入，输出为力、分离占比、发生滑移标记和周期闭合误差。此处 panels 控制传递矩阵初始步长，rtol 只参与端点处理和射击等容差。对不同预载、频率和谐波数，均需重新验证。
