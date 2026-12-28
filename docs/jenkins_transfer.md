# 全程贴合的叶冠怎样少算几次滑移方向？

[周期传递实验](../nhp/forces/jenkins_transfer.py) · [半角方程](jenkins_half_angle.md) · [周期射击](jenkins_reference.md) · [整块核验](../tests/test_jenkins_transfer.py)

持续贴合时，摩擦弹簧的初始偏置 $c_0$ 需要求解。对同一条位移轨迹，射击算法每次试探 $c_0$ 都会改变入滑相位和方向。这里可以复用的量是**相位之间的线性传递矩阵**。每轮仍重新定位入滑和卸载事件，最终对收敛轨迹求整块导数。

实验仅支持一周期内法向压力严格为正的规则轨迹。发生分离时，继续使用[开闭弧切线](jenkins_open_tangent.md)。下文所有时间来自原始 H8 小网格。网格加密、有限元求解和整条峰线搜索需要另测。

## 1. 哪一步费时

在 EO4、H7、3 N 的峰附近，对前三个接触点做一次调用剖析。连续力和局部切线合计约 0.503 s，其中 0.367 s 在滑移角 ODE、0.057 s 在确定粘着后的下一次入滑、0.037 s 在最终变分与周期导数拼接。三个点共经过 14 次整周传播、28 段滑移，只有最后 6 段滑移的轨迹用于力积分与变分。

仅加速最后的导数拼接，在这个算例里最多节省约 7%。因此这次保持变分方程、静态偏置、事件根与周期射击收敛条件，改动集中在每轮射击都会重复的方向传播。

## 2. 一点一周期，重用什么

设 $R=\mu N>0$，$E=(E_1,E_2)^\mathsf T$ 为双切向弹簧试算力，撇号为相位导数。滑移时 $T=Ru$，$u=(\cos\phi,\sin\phi)^\mathsf T$。用[半角向量](jenkins_half_angle.md)表示方向，构造

$$
A(\theta)=\frac{1}{2R}
\begin{bmatrix}E'_1&E'_2\\ E'_2&-E'_1\end{bmatrix},\qquad
U'=A U,\qquad U(0)=I .
$$

固定该点的 Fourier 系数和参数后，$A$ 与 $c_0$ 无关。用 12 点 Gauss 配点计算 $U$，保留每步的传递矩阵和节点值。某轮射击在 $s$ 入滑，入口单位方向为 $u_s$，取一个对应的单位半角向量 $v_s$。解$2\times2$ 线性系统

$$
U(s)p=v_s,\qquad v(\theta)=U(\theta)p,\qquad
u(\theta)=\frac{(v_1^2-v_2^2,\,2v_1v_2)^\mathsf T}{v_1^2+v_2^2}.
$$

即使某段实际处于粘着，$U$ 依然可以作为数学上的基本矩阵延拓到该段。物理粘着力仍由 $E+c$ 计算。下一次入滑要重新确定 $s,u_s,p$。

卸载以 $\lambda=u^\mathsf T E'-R'$ 从正转负为准。代码直接对所有候选节点计算

$$
\|v\|^2\lambda=(v_1^2-v_2^2)E'_1+2v_1v_2 E'_2-\|v\|^2R'.
$$

在第一个变号区间内作局部重心插值和 Brent 求根。若 $e$ 为本段终点，切向记忆衰减量为

$$
L=\int_s^e\frac{\lambda}{R}\,d\theta
=\log\|U(e)p\|^2-\log\frac{R(e)}{R(s)}.
$$

射击用 $e^{-L}u_\perp(e)u_\perp(s)^\mathsf T$ 传递偏置的一阶变化。最终收敛的每段滑移，才将时间区间截到实际事件位置并作 Fourier 投影。

## 3. 为什么不能把初始摩擦记忆固定住

令 $c_1=\mathcal P(c_0,q)$ 为走完一周后的偏置，$q$ 是输入的力单位 Fourier 系数。对 $c_0=\mathcal P(c_0,q)$ 求导得

$$
(I-\mathcal P_c)\,\delta c_0=\mathcal P_q\,\delta q .
$$

原有[连续变分模块](../nhp/forces/jenkins_variation.py)同时传递 $3(1+2H)$ 个输入方向和两个初始偏置方向，解上面的 $2\times2$ 系统，并把 $\delta c_0$ 对力投影的贡献加回。缓存的矩阵只用于名义轨迹，导数继续采用固定物理相位下的变分方程，不能把 $U$ 当作参数扰动下不变的量。

可用圆形滑移独立验证。取 $R=1$、$E=a(\cos\theta,\sin\theta)^\mathsf T$、$a>1$，切力方向超前 $\alpha=\arccos(1/a)$。令 $b=\sqrt{1-a^{-2}}$，切力第一分量的余弦、正弦系数及导数分别是

$$
F_1=(a^{-1},-b),\qquad
\frac{dF_1}{da}=(-a^{-2},-1/(a^3b)).
$$

在 $a=1.01$、$1.10$ 上，测试同时核对力和导数，并检查每个接触点只构造一次传递矩阵。接近 $a=1$ 时 $b$ 趋于零，导数本身趋于无穷，要把物理切换和数值误差分开。

## 4. 两类失效要分别看

**传递矩阵病态。** 因 $\operatorname{tr} A=0$，连续解满足 $\det U=1$。此时 $\|U\|_F^2=\kappa_2(U)+1/\kappa_2(U)$。实现会检查 Gauss 节点、步末和入滑位置，要求行列式偏差小于 $10^{-8}$ 且 Frobenius 范数平方小于 128。阈值是保守的实验选择，检查点有限，无法给出全周期严格误差界。

同一圆形滑移取 $a=1.4$ 时，$U(2\pi)$ 条件数约为 961。周期传递实验会明确拒绝，原角度 ODE 仍能恢复余弦系数 $1/1.4$。此时减小步长可以改善传递矩阵的离散精度，但不会消除连续基本矩阵的方向放大。

**摩擦周期本身接近退化。** 即使 $U$ 条件良好，$I-\mathcal P_c$ 仍可能接近奇异。与原变分一致，若该矩阵最小奇异值小于 $10^{-8}$，则拒绝报告切线。全周期纯粘着另走原来的最小范数偏置和活动约束导数。角度积分和传递矩阵均不参与纯粘着求解。

## 5. H8 小网格实测

取 16 对节点，EO4，H7，$k_n=0.22$ N/µm、$k_t=0.10$ N/µm、$\mu=0.3$。每个工况先用 512 个返回间隔求初值，然后在同一频率用逐谐波直接柔度和连续接触校正。预载沿半径分配为 $P_i=P+t d_i$，$d_i$ 在面积权重下均值为零且 $\max|d_i|=1$。以下是三个**指定频率**的平衡与线性化，频率取自峰附近的既有计算。没有在这里重新搜索驻点。

| 频率 Hz | 平均预载 N | 径向分配量 N | 轴向基幅 µm | ODE 力与切线 s | 周期传递 s | 中位数比 | 最大块元素差 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2805.293060 | 3.000000 | 0 | 7.13854554 | 1.430 | 0.425 | 3.37 | $5.27\times10^{-15}$ |
| 2778.917706 | 2.242328 | 0 | 6.73187224 | 1.510 | 0.448 | 3.37 | $6.06\times10^{-15}$ |
| 2779.581826 | 2.221786 | 0.320733 | 6.68298569 | 1.327 | 0.360 | 3.69 | $5.53\times10^{-15}$ |

表中两种方法均固定在原 ODE 求得的同一轨迹，panels 为 64、rtol 为 $10^{-11}$，交替先后顺序测三轮，速度比按未舍入的墙钟时间中位数计算。最大力系数差小于 $7.38\times10^{-16}$ N。这里比较乘面积份额前的每点力和 $45\times45$ 局部导数块。

另从同一初值分别跑完整的两步牛顿校正与一次伴随求解。三个工况依次为 4.84 → 1.34 s、6.52 → 1.49 s、4.20 → 1.08 s，各测一次。两种方法的位移系数最大差小于 $6.0\times10^{-15}$ µm，最终谐波残差最大分量小于 $6.3\times10^{-15}$ µm。固定频率下对平均预载、法向刚度、切向刚度、摩擦系数四项的幅值导数逐项核对，各自的数值差均小于 $4.3\times10^{-14}$。两种方法共用粘滑判定和变分算法，因此相符只说明方向传播的一致性，不能替代独立解析解或 H 加密。

Windows，Core Ultra 9 290HX Plus，Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1，OMP、MKL、OpenBLAS 线程环境变量为 1，低优先级进程，存在并发负载。计时排除有限元装配、直接柔度和初值计算。矩阵按单个接触点分配，用完即释放。另在 3 N 的 H7 已有固定轨迹上用 tracemalloc 查看一次调用的跟踪分配峰值，1、4、16 点约为 1.83、1.94、2.19 MiB。16 点下原 ODE 约为 1.34 MiB。这些量只覆盖跟踪到的分配，不代表进程总内存。

### 从局部导数到完整求峰

在同一原网格 H7 上，分别用默认 ODE 与周期传递运行 `python -m papers.2011_multiparametric_peaks.pressure --solver pardiso --neighbors`，第二次加 `--transfer`。两次都重新求均压谷底、两参数设计和四个邻峰，再用 ODE 重放接触力。六点峰频最大差小于 $5\times10^{-13}$ Hz，峰高最大差小于 $2\times10^{-15}$ µm。单次命令耗时约 344 s 和 99 s，包括解释器启动、装配、稀疏回代、求峰和文件输出。两次运行时存在不同的后台负载，单次整流程时间仅供估算。局部速度应看上方的交替配对试验。

## 6. 复算

独立使用时，调用下列函数即可。输入三行分别是法向和两个切向的力单位实 Fourier 系数，顺序为直流、各阶余弦、正弦。返回约定同原有连续切线。

~~~python
import numpy as np
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_transfer import project_and_tangent

q = np.zeros((1, 3, 3))
q[0, 1, 1] = q[0, 2, 2] = 1.1
law = Law(1, 1, 1, 1, method="continuous", rtol=1e-11)
force, opened, slipped, defect, tangent = project_and_tangent(q, law)
print(force[0, 1, 1:], defect, tangent.shape)
~~~

以下为表格复算脚本，需要[公开 H8 网格](../papers/README.md)。设置 `Law(..., method="continuous", transfer=True)` 后，联合力与切线投影使用周期传递。独立残差重放仍按角度 ODE 积分。若预计会出现分离或矩阵病态，保持默认的 `transfer=False`。在[预载分布算例](shroud_pressure.md)中可以直接加上 `--transfer` 比较整次求峰。

~~~python
from dataclasses import replace
from importlib import import_module
from math import tau
from time import perf_counter
import numpy as np
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_transfer import project_and_tangent as cached
from nhp.harmonic import distributed
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid
from nhp.harmonic.jenkins import pairs
from papers.shroud import sectors, surface, Case

reference = distributed.project_and_tangent
gradient = import_module("papers.2006_direct_resonance.distributed").gradient
frames, area, face = sectors(1)
surf = surface(face, area, 0)
radius = np.linalg.norm(face[:, :2], axis=1)
direction = radius - area @ radius / area.sum()
direction /= np.max(abs(direction))

def solve(eq, seed, method):
    start = perf_counter()
    orbit, tangent = eq.newton(seed.displacement, with_tangent=True)
    case = Case(surf, eq.law, orbit)
    adj = tangent.solve(gradient(case), transpose=True)
    slopes = {k: -np.vdot(adj, col) for k, col in tangent.partials.items()}
    elapsed = perf_counter() - start
    print(method.__module__, elapsed, orbit.iterations, abs(case.axial),
          np.max(abs(tangent.residual)), slopes["preload"])
    return orbit, slopes

settings = [(2805.2930598883304, 3.0, 0.0),
            (2778.917705622616, 2.2423279961586036, 0.0),
            (2779.5818257804544, 2.2217856775862725, 0.3207327485716129)]

for hz, p, tilt in settings:
    maps = [frames[h % 2].direct(tau * hz * h) for h in range(8)]
    g, free = surf.project(maps)
    law = Law(0.22, 0.10, p, 0.30, 512)
    offset = tilt * direction if tilt else None
    sampled = JenkinsBalance(g, free, area, law, grid=PhaseGrid(2), preload_offset=offset)
    seed = sampled.newton(fallback=1e-7)
    law = replace(law, method="continuous", samples=64, rtol=1e-11)
    eq = JenkinsBalance(g, free, area, law, preload_offset=offset)
    base, a = solve(eq, seed, reference)
    fast_eq = JenkinsBalance(g, free, area, replace(law, transfer=True), preload_offset=offset)
    fast, b = solve(fast_eq, seed, cached)
    print(hz, np.max(abs(base.displacement - fast.displacement)),
          max(abs(a[k] - b[k]) for k in a))

    q = eq.scaled(pairs(base.displacement.reshape(8, -1)))
    times = {reference: [], cached: []}
    outputs = {}
    for order in [(reference, cached), (cached, reference), (reference, cached)]:
        for method in order:
            start = perf_counter()
            outputs[method] = method(q, law)
            times[method].append(perf_counter() - start)
    old, new = outputs[reference], outputs[cached]
    np.testing.assert_array_equal(old[2], new[2])
    print("seconds", np.median(times[reference]), np.median(times[cached]))
    print("errors", np.max(abs(old[0] - new[0])), np.max(abs(old[-1] - new[-1])))
~~~

~~~bash
python -m unittest tests.test_jenkins_transfer tests.test_jenkins_variation
~~~
