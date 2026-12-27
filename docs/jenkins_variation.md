# 一次连续时间积分能给出全部谐波的切线吗？

[正压轨道](jenkins_reference.md) · [分离与重接触](jenkins_open.md) · [分离端点的灵敏度](jenkins_open_tangent.md) · [代码](../nhp/forces/jenkins_variation.py) · [独立检验](../tests/test_jenkins_variation.py)

在二维切向接触中，切力贴着摩擦圆滑动，方向角本身也是未知量。即使每个时间点的力已经相当准确，离散的切换相位仍可能让微小灵敏度变号。这里沿同一条连续轨道传播所有输入的变化。默认的离散返回映射保留为快速求解器。

## 1　先看一个圆周运动

规定恒定摩擦半径 $R=1$，弹性试力 $E=a(\cos\theta,\sin\theta)^\mathsf{T}$，$a>1$。切力向量在圆上匀速转动，超前角 $\alpha$ 满足 $a\cos\alpha=1$。第一切向的余弦和正弦系数、以及对半径 $a$ 的导数分别为

$$
T_{1,c}=\frac1a,\qquad T_{1,s}=-\sqrt{1-a^{-2}},\qquad
\frac{d T_{1,c}}{d a}=-\frac1{a^2},\qquad
\frac{d T_{1,s}}{d a}=-\frac1{a^3\sqrt{1-a^{-2}}}.
$$

当 $a\downarrow1$，力有限，第四项却发散。在 $a=1$ 强行指定一条有限切线会掩盖粘滑边界。测试同时检验 $a=1.4,1.01$ 的解析值和 $a=1$ 时的拒绝路径。

~~~python
import numpy as np
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_tangent import project_and_tangent

law = Law(1, 1, 1, 1, samples=64, method="continuous", rtol=1e-11)
direction = np.zeros((1, 3, 3))
direction[0, 1, 1] = direction[0, 2, 2] = 1
force, opened, slipped, defect, blocks = project_and_tangent(1.4*direction, law)
derivative = (blocks[0] @ direction.ravel()).reshape(3, 3)
print(force[0, 1, 1:], derivative[1, 1:])
~~~

输入形状是 $(m,3,2H+1)$，行顺序为法向、切向一、切向二。列顺序为直流和各阶的余弦、正弦系数。先把位移乘相应刚度得到力单位的 $q$，不含预载或节点面积。此处 64 规定 ODE 步长上限的一部分，正压段最大步长是 $2\pi/\max(64,16H)$。分离时使用对数坐标。积分器还会根据误差控制细分。

## 2　滑移弧只需一条标量变分方程

令 $B$ 为实 Fourier 行基，$E=(Bq_1,Bq_2)^\mathsf{T}$，$R=\mu(P+Bq_n)>0$。滑移时 $T=Ru$，$u=(\cos\phi,\sin\phi)^\mathsf{T}$，$u_\perp=(-\sin\phi,\cos\phi)^\mathsf{T}$。点号在此表示对相位的导数。

$$
\dot\phi=\frac{u_\perp^\mathsf{T}\dot E}{R},\qquad
\lambda=u^\mathsf{T}\dot E-\dot R,\qquad
\dot T=\dot E-\lambda u .
$$

在固定物理相位求变分，定义 $\eta=R\,\delta\phi$。用 $\delta u_\perp=-u\,\delta\phi$ 消去方向角导数，得到

$$
\dot\eta+\frac{\lambda}{R}\eta=
u_\perp^\mathsf{T}\delta\dot E-\dot\phi\,\delta R,\qquad
\delta T=u\,\delta R+u_\perp\eta.
$$

每个待求的谐波系数只改变右端。代码把所有基函数排成一排，再附加两列未知初始切向记忆。对一个 ODE 小段 $[a,b]$ 令 $L(t)=\int_a^t\lambda/R\,d\theta$，右端为 $g$。于是

$$
\eta(t)=e^{-L(t)}\left[\eta(a)+\int_a^t e^{L(s)}g(s)\,ds\right].
$$

这个积分因子表达式可以直接解释记忆衰减。代码用[共享 Gauss 配点法](../nhp/forces/jenkins_quadrature.py)计算同一方程，避免对很大的 $L$ 取指数。令 $h=(b-a)/2$，$C_{ij}$ 表示第 $j$ 个 Lagrange 基函数从 $-1$ 积到第 $i$ 个 Gauss 点的积分。对原轨道稠密输出给出的 $d=\lambda/R$ 和所有方向的右端矩阵 $g$，同一段一起解

$$
\big[I+hC\,\mathrm{diag}(d)\big]Y=\mathbf1\,\eta(a)+hCg .
$$

每段每个方向只有 12 个阶段变量。若估计的 $(b-a)\max |d|>4$ 则局部细分，细分后仍超过 8 则拒绝计算。所得 $\delta T$ 乘 $B$ 和 Fourier 权重求矩。全周期贴合时只做一次局部周期射击和一次批量变分，主要内存为每个节点的 $3(2H+1)$ 阶局部块及单点弧段的积分工作区。

## 3　事件、周期闭合与全粘偏置

粘着时 $T=E+c$，常量 $c$ 记录这次粘着的起点。由粘入滑，两侧速度相差沿 $u$ 的法向分量，横向投影消去事件时刻的移动，于是 $\eta^+=u_\perp^\mathsf{T}(\delta E+\delta c)$。从滑到粘时 $\lambda=0$，$\dot T=\dot E$，故 $\delta c^+=\delta T-\delta E$。两段的力在切换点连续，变分 Fourier 积分的公共端点项相消。分离会清空记忆，其重接触初值及末端处理见[分离弧切线](jenkins_open_tangent.md)。

正压下有滑移时，传播一周得 $\delta c_{2\pi}=D_q\,\delta q+D_c\,\delta c_0$。周期闭合需要解

$$
(I-D_c)\delta c_0=D_q\,\delta q.
$$

矩阵只有两阶。若最小奇异值低于 $10^{-8}$，拒绝用它给灵敏度背书。全粘时 $I-D_c=0$，此时要遵从已选择的物理历史约定。这里取所有可行静态偏置中范数最小者。若零偏置严格可行，则 $\delta c=0$。若两个独立接触圆约束活跃，分别取

$$
u_j^\mathsf{T}\delta c=\delta R_j-u_j^\mathsf{T}\delta E_j,\quad j=1,2 .
$$

单约束活跃时还必须对最大相位条件 $\partial_\theta(\|E\|-R)=0$ 求导。否则偏置的横向变化会算错。约束退化、接近擦边或活跃集不唯一时可能没有常规导数。全粘状态的偏置选择也不代替真实装配历史。

## 4　把变分接回非线性平衡

~~~python
from nhp.harmonic.distributed import JenkinsBalance

# G, free, area 是频域柔度、外力自由响应和面积份额
eq = JenkinsBalance(G, free, area, law)
orbit, linear = eq.newton(initial, with_tangent=True)
dq_dP = linear.solve(-linear.partials["preload"])
~~~

选择 §1 的连续模式后，残差、Jacobian、全阶回代均使用同一个连续力。提供初值时用已收敛的离散位移相量。每个接受状态只保留一套局部变分，<code>with_tangent=True</code> 返回末次已验收的线性化。正反向求解均复用它。选项禁止用差分替代模糊切线。该路径用于定量复核，离散返回仍适于大范围扫频。

| 对照 | 省掉哪一步 | 会发生什么 |
|---|---|---|
| 固定初始记忆 | 忽略两列周期闭合 | 计算的是单周期初值的导数，常量切向偏置也可能造成虚假灵敏度 |
| 离散返回 | 不积分弧内的转角方程 | 收敛到相位网格对应的方程，对弱导数要改变网格重新求峰 |
| 只替换切线 | 残差仍用旧投影 | Newton 与伴随对应不同的方程，不能据此报告连续模型的参数导数 |
| 一致连续投影 | 每点射击并传播变分 | 成本随事件数和阶次增长，仍需改变谐波截断并检查事件遗漏 |

回归覆盖圆周解析导数、单切向事件级 Jacobian、三种全粘约束、混合分离、切向常量、任意时间平移、整个平衡解的四项参数差分，以及失效路径。在真实叶冠上怎样区分积分误差和谐波截断误差，见[重新求峰与灵敏度](shroud_continuous.md)。

~~~bash
python -m unittest tests.test_jenkins_variation tests.test_jenkins_open_tangent tests.test_shroud_peaks
~~~
