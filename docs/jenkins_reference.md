# 滑移轨道走错了，还是 Fourier 积分没算准？

[连续时间参考](../nhp/forces/jenkins_reference.py) · [离散返回](../nhp/forces/jenkins.py) · [弦积分](../nhp/forces/chord.py) · [周期闭合](jenkins_closure.md) · [回归测试](../tests/test_jenkins_reference.py)

叶冠摩擦功在 64 步时低估 5.63 nJ，增加到 128 步反而低估 8.51 nJ。固定同一条振动轨道，连续求解两个切向的摩擦历史，再改变最后的积分规则，可以看到**两种误差在 64 步时部分抵消，在 128 步时同号叠加**。

这一页只讨论法向压力全周期严格为正的接触点。参考程序采用连续滑移方程，适合少量低阶轨道的独立复核。它逐点计算，不依赖原程序的返回映射、弦积分或周期初值。位移仍是有限阶 Fourier 近似，连续求解摩擦力并不消除谐波截断、结构柔度或空间网格误差。

## 1. 在同一位移下把误差拆开

令 $\mathcal P$ 为区间积分投影，$\mathcal P_m$ 为 $m$ 点等相位 Fourier 投影。$T(\theta)$ 是连续摩擦轨道，$T_m$ 是离散算法在节点上给出的切力。两项之和严格等于总误差

$$
\mathcal P_m T_m-\mathcal P T =
\underbrace{\mathcal P_m T-\mathcal P T}_{\text{等距投影误差}}
+\underbrace{\mathcal P_m(T_m-T)}_{\text{离散演化误差}}.
$$

第一项只改变取样和积分，第二项只改变节点处的切力。在位移固定时，周期功对力系数是线性的，所以功差也能直接相加。不能把两项的最大绝对值相加当成总误差。

[原始 H8 八叶盘](shroud_patches.md)取 16 对接触点、EO4、H3、预载 3 N。$k_n=0.22$、$k_t=0.10$ N/µm，$\mu=0.30$。用 512 步、面积平均轴向基波锁相的驻点位移，频率 2805.434928579 Hz。下表每一行都固定这条位移、采样相位及面积权重。连续参考功为 **19.125759564 µJ/周期**。

| 步数 $m$ | 等距投影功差 nJ | 返回映射演化功差 nJ | 返回映射总功差 nJ | 弦积分总功差 nJ |
|---:|---:|---:|---:|---:|
| 16 | −80.35277 | −6.92236 | −87.27513 | −87.27498 |
| 32 | −5.21789 | −6.99286 | −12.21076 | −12.21069 |
| 64 | +1.45886 | −7.08682 | −5.62796 | −5.62792 |
| 128 | −1.43936 | −7.06796 | −8.50732 | −8.50730 |
| 256 | −0.06108 | −1.81255 | −1.87364 | −1.87363 |
| 512 | −0.07069 | −0.44943 | −0.52012 | −0.52011 |
| 1024 | −0.00994 | −0.07867 | −0.08861 | −0.08861 |

16 到 128 步的演化功差一直在约 −7 nJ 附近。弦积分能准确描述直线段上的滑移，但仍把两个采样点之间的真实位移和法向载荷近似为线性变化。以第一对节点为例，独立重算得到跨周期滑移弧在相位 0.01494 rad 处释放。128 步的第一个间隔长 0.04909 rad，整段延伸落在一个间隔内。若两个采样点之间有转向，连接两点的弦就未必包含这次转向。改变局部积分公式不能保证找回这部分信息。

与此同时，64、128、512、1024 步的返回映射局部力系数最大误差依次为 313.11、232.48、16.10、4.50 µN，均按乘接触面积前的力计。局部力的最大误差变小，整面摩擦功的绝对误差仍可能暂时上升。建议同时看力、功和接触状态，避免用相邻两级的单个观测量判断收敛。

## 2. 从圆盘约束推到连续运动

使用与原投影一致的输入 $q=(k_n x_n,k_t x_1,k_t x_2)$，单位 N。每行按 $[a_0,a_1,b_1,\ldots,a_H,b_H]$ 排列，取实基 $B(\theta)$ 和压缩为正的法向位移。定义

$$
N=P+B q_n,\qquad R=\mu N,\qquad
E=(Bq_1,Bq_2)^\mathsf T,\qquad T=E+c,\qquad \|T\|\le R .
$$

$c$ 是力单位的滑块偏置。下文撇号均表示对相位 $\theta$ 的导数。

**全粘。** 找一个周期内恒定的 $c$，在所有满足约束的偏置中选择范数最小者。每次加入一个被违反的相位圆盘，直到找出可行偏置或圆盘交集为空。非零偏置还需校正活动相位。记 $u_j=(E_j+c)/R_j$，解

$$
c+\sum_j\eta_j u_j=0,\qquad
\|E_j+c\|=R_j,\qquad u_j^\mathsf T E'_j=R'_j,\qquad \eta_j\ge0.
$$

最后再次验证全周期。只把圆盘的径向违约量压低，仍可能留下较大的切向偏置误差。零摩擦系数单独返回零切力。

**粘着弧。** $c$ 恒定。$g(\theta)=\|E+c\|^2-R^2$ 的最高阶为 $2H$。用复 Fourier 系数卷积构造 $g$，在驻点之间用原函数定位首次向外穿越。通过区间矩直接积分 $E+c$。不要求滑移发生在均匀网格上。

**滑移弧。** 在入口以切力方向和对应正交方向建立局部基。令 $T=Ru$，$u=(\cos\phi,\sin\phi)$，$u_\perp=(-\sin\phi,\cos\phi)$。干摩擦滑移方向与 $u$ 一致，令 $c'=-\lambda u$。将 $T'=E'-\lambda u=R'u+R\phi' u_\perp$ 分别投影到两方向，得到

$$
\phi'=\frac{u_\perp^\mathsf T E'}{R},\qquad
\lambda=u^\mathsf T E'-R'.
$$

$\lambda>0$ 时继续滑移。它从正变负时定位释放点，重置 $c=Ru-E$ 后接回粘着弧。代码用 DOP853 计算相对转角，对每个自适应步的稠密输出做 12 点 Gauss 积分，同时检查弧内径向加载。相对角使单向滑移的转角增量保持严格为零。

**周期射击。** 设 $C(c)$ 为一圈后的偏置。滑移期间的角向扰动满足 $\delta\phi'=-(u^\mathsf T E'/R)\delta\phi$。代入 $\lambda$ 并把角度扰动换回切力扰动，得到每条滑移弧的初值传递矩阵

$$
Q_{ab}=\exp\!\left[-\int_a^b\frac{\lambda}{R}\,d\theta\right]
u_\perp(b)u_\perp(a)^\mathsf T.
$$

粘着弧上的偏置扰动不变。沿周期按顺序左乘，必要时计入初值投影的导数。求 $(I-Q)\,\Delta c=C(c)-c$，试探过大时逐次折半。既检查周期缺口，也检查初值修正量，防止[弱收缩导致的假闭合](jenkins_closure.md)。最后用确认过的初值重新积分整圈。

以上推导用于连续参考轨道。离散 HB 的 Newton 校正仍须对实际采用的投影求导，见[离散雅可比](jenkins_tangent.md)。

## 3. 圆周滑移时，弦积分确实能改善精度

取 $R=1$ N，$E=\rho(\cos\theta,\sin\theta)$，$\rho=1.2$ N。连续稳态解的切力角度超前输入 $\alpha=\arccos(1/\rho)$，两切向基波系数矩阵为

$$
\begin{bmatrix}
\cos\alpha & -\sin\alpha\\
\sin\alpha & \cos\alpha
\end{bmatrix}.
$$

下表比较四个基波系数的最大绝对误差。返回映射每步只做径向投影，弦积分精确处理直线段的切向演化。此处切力方向持续旋转，步内角度变化对结果很重要。

| $m$ | 返回映射误差 N | 弦积分误差 N |
|---:|---:|---:|
| 16 | 0.14711 | 0.023579 |
| 32 | 0.07798 | 0.005832 |
| 64 | 0.04000 | 0.001454 |
| 128 | 0.02023 | 0.000363 |

连续参考在默认容差下误差 $2.5\times10^{-15}$ N 以内。这个解析圆轨道上，返回映射约呈一阶、弦积分约呈二阶收敛。不能据此推断任意间歇滑移的收敛阶。另一个独立检验用 $E=(A\cos\theta,\beta)$、$A>1$、单位切向刚度及单位摩擦半径。正峰后第一段粘着止于 $\arccos(1-2/A)$，整圈耗能为 $4(A-1)$，常值 $\beta$ 不改变耗能。

单点圆轨道的 64 步返回映射、64 步弦积分、默认连续参考分别用时 7.60（7.45 至 8.43）、55.93（55.32 至 58.52）、98.44（94.58 至 102.28）ms。Windows、Core Ultra 9 290HX Plus、Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1，BLAS 和 OpenMP 单线程，低优先级进程。每项预热一次再测五次，报告中位数及范围。三者精度不同，这组数字只用于估算复核成本。

## 4. 如何复算与判断适用性

将 rtol 从 $10^{-10}$ 收紧至 $10^{-12}$，同时将 panels 从 64 提至 256。对上面的叶冠轨道，最大局部力系数差为 $1.84\times10^{-13}$ N，最大闭合差从 $2.43\times10^{-11}$ 降至 $3.65\times10^{-13}$ N 以内。移除锁相平移再变换回相同坐标，参考力系数最大差低于 $3.2\times10^{-13}$ N。两种检查都只针对固定轨道。

下面用 SciPy 直接求驻点频率处的柔度，重新求位移。与表格使用的原有驻点缓存相比，位移相量最大差约 $2.2\times10^{-8}$ µm，参考功约为 19.12575954 µJ。这里没有重新搜索连续时间模型的驻点。运行前按[文献索引](../papers/README.md)准备 H8 网格。

~~~python
from dataclasses import replace
from math import tau
import numpy as np
from nhp.forces.jenkins import Law, project
from nhp.forces.jenkins_reference import reference
from nhp.harmonic.distributed import JenkinsBalance, PhaseGrid, rotate
from nhp.harmonic.jenkins import pairs, phasors
from papers.shroud import sectors, surface

hz = 2805.434928579
frames, area, face = sectors(1)
maps = [frames[h % 2].direct(tau * hz * h) for h in range(4)]
law = Law(0.22, 0.10, 3, 0.30, 512)
eq = JenkinsBalance(*surface(face, area, 0).project(maps), area, law, grid=PhaseGrid(2))
x = eq.solve().displacement
q = pairs(x.reshape(4, -1))
angle, _ = eq.grid.phase(q, area)
trial = rotate(eq.scaled(q), angle)

def work(f):
    reaction = phasors(rotate(f, -angle) * area[:, None, None])
    product = reaction[:, :, 1:] * x[:, :, 1:].conj()
    return np.pi * np.arange(4) @ product.imag.sum(axis=(1, 2))

F, opened, slipped, defect = reference(trial, law)
print(work(F), defect.max())
for m in (64, 128, 512):
    sampled = reference(trial, law, sample_count=m)[0]
    returned = project(trial, replace(law, samples=m))[0]
    chord = project(trial, replace(law, samples=m, method="chord"))[0]
    print(m, 1000 * work(sampled - F), 1000 * work(returned - sampled),
          1000 * work(returned - F), 1000 * work(chord - F))  # nJ
~~~

默认 reference 返回四项，顺序与 project 一致。输入、输出都尚未乘面积，法向输出已扣除预载。law.samples 与 law.method 不改变连续参考。sample_count 只对已经求得的连续轨道作最后的均匀取样。panels 控制滑移积分最大相位步长 $2\pi/\max(\mathrm{panels},16H)$。

法向擦边、分离、退化全粘约束、周期射击矩阵近奇异或历史未闭合会显式报错。滑移释放由数值事件检测，有限检查点无法严格排除极窄的多次切换。高阶多项式重根和接近零的摩擦半径会降低数值可靠性。应联合检查容差、最大步长和相位平移。圆轨道、单向轨道及其余无需网格的测试可直接运行。

~~~bash
python -m unittest tests.test_jenkins_reference
~~~
