# 谐波平衡的基本理论

[返回 README](../README.md) · [算法与代码解读](algorithms.md)

给定激励频率，要求解的是**一个周期内的稳态波形**。谐波平衡法（harmonic balance，HB）用有限个 Fourier 系数表示整条波形，要求运动方程在每个保留谐波上都平衡。下面从运动方程推到程序里的向量，再用一个手算例子检查力和切线。

## 1. 位移如何变成未知向量

设 $n$ 个自由度的位移为 $x$，非线性元件的参数为 $p$，基频为 $\omega$（rad/s），相位为 $\theta=\omega t$。考虑与激励同周期的响应，取最高阶 $H$。

$$
M\ddot x+C\dot x+Kx+f_N=f_E,\qquad
x(\theta)=a_0+\sum_{h=1}^{H}
\big[a_h\cos(h\theta)+b_h\sin(h\theta)\big].
$$

每个 $a_h,b_h$ 都是 $n$ 维向量。将同一阶的所有自由度依次排入余弦块、正弦块，得到

$$
q=\operatorname{col}(a_0,0,a_1,b_1,\ldots,a_H,b_H).
$$

程序用一行张量存放 $q$，记作 `X`。第二块是零占位，保持每阶布局一致。`Nf = n`，`Nh = H + 1`，`Nt` 是每周期采样点数。例如两个自由度保留两阶谐波时，`X` 有 12 个槽，其中 2 个是占位。

```python
import torch
from nhp import Model, HarmonicLoad, HBConfig, HarmonicBalance, NewtonSolver
from nhp.forces import Cubic

model = Model(K=[[40,-4],[-4,80]], C=[[0.4,0],[0,0.6]], M=[[1,0],[0,1]])
fl = HarmonicLoad((0,), sine=10)
problem = HarmonicBalance(model, fl, Cubic((0,), k=2), HBConfig(harmonics=2))
w = 4.0
X = NewtonSolver(problem).solve_w_X(w)
Nh, Nf, aft = problem.Nh, problem.Nf, problem.aft
pairs = X.reshape(Nh, 2, Nf)
a, b = pairs[1, :, 0]           # 第一自由度的基频系数
A1 = torch.hypot(a, b)          # 基频幅值
x = aft.freq_time(X)            # 所有自由度的位移样本
velocity = w * aft.freq_time(X, order=1)
```

[`freq_time`](../nhp/forces/projection.py) 的 `order` 表示对相位求导。换成物理时间导数要乘 $\omega^{\mathrm{order}}$。例如一阶导数将第 $h$ 阶系数变为 $h\omega(b_h,-a_h)$，这就确定了阻尼块的正负号。

## 2. 每个谐波上平衡什么

将运动方程投影到余弦和正弦基上。[动力刚度](../nhp/harmonic/linear.py) 逐阶组装 $A=\operatorname{diag}(A_0,\ldots,A_H)$，再由 [HarmonicBalance](../nhp/harmonic/balance.py) 加入非线性力和外力。

$$
A_h=
\begin{bmatrix}
K-(h\omega)^2M & h\omega C\\
-h\omega C & K-(h\omega)^2M
\end{bmatrix},\qquad
R(q,\omega,p)=Aq+F_N(q,p)-F_E(\omega)=0.
$$

线性部分各阶相互独立，非线性力会耦合不同阶。例如 $x=\cos\theta$ 时，立方弹簧产生 $k(3\cos\theta+\cos3\theta)/4$。若只保留基频，平衡方程就看不到三次谐波上的残差。**迭代收敛**和**增加谐波阶数后结果收敛**需要分别检查。

对转速相关的[同步转子](../nhp/models/rotor.py)，上述矩阵中的 $C,K$ 分别换成 $C_0+\omega C_1$ 和 $K_0+\omega K_1+\omega^2 K_2$。计算频率导数时也要对这两项求导。

## 3. 非线性力与周期历史

记 $[s]_+=\max(s,0)$。下面的力按运动方程左侧的恢复力约定书写，见 [非线性力目录](../nhp/forces/)。

| 力元 | 局部力律 | 物理含义 |
| --- | --- | --- |
| `Cubic` | $kx^3$ | 位移越大，切线刚度 $3kx^2$ 的绝对值越大 |
| `Gap` | $k[x-g]_+$，$k>0$ | 超过间隙 $g$ 才受力 |
| `DoubleGap` | $k([x-g]_+-[-x-g]_+)$ | 两侧各有一个限位 |
| `Rub` | $k[r-g]_+(I+\mu J_{90})x/r$，$r=\lVert x\rVert>0$ | $J_{90}$ 将径向向量逆时针转 $90^\circ$，原点取零力 |

**Jenkins 摩擦**还要记录切向弹簧的历史。设切向位移为 $u$，法向位移为 $y$。在耦合模型中 $N=[n_0+k_y y]_+$，在规定法向载荷的模型中 $N=[n_0+A_N\sin(\theta+\phi)]_+$，其中 $A_N$ 对应载荷参数 `a0`，固定相位 `phase` 以弧度给出，默认为零。相对同一外激励取 $\phi=0$ 或 $\pi/2$ 会改变粘滑时序，见[图 5–7 的相位对照](../examples/2003_friction_interface/README.md)。耦合模型向系统返回切向力 $T$ 和相对预载的法向增量 $N-[n_0]_+$。

$$
E=k_x(u-u_{\mathrm{ref}}),\quad T=E+c,\qquad
-\mu N-E\le c\le\mu N-E.
$$

参考位移 $u_{\mathrm{ref}}$ 在一个周期内固定。粘着时保留偏置 $c$，越界时把它截到区间边缘，得到滑移力 $T=\pm\mu N$。分离时两个边界重合，$T=0$。周期解要求一周后历史闭合。全粘着时若可行偏置不唯一，程序默认取可行区间的中点。跨过 $\theta=0$ 的接触段要连续传递历史。

## 4. 如何把力投影回频域

以一个局部力通道为例。直流分量是周期平均值，正阶余弦、正弦的归一化系数是直流的两倍。

$$
F_0=\frac{1}{2\pi}\int_0^{2\pi} f(\theta)\,d\theta,\qquad
\begin{bmatrix}F_{c,h}\\F_{s,h}\end{bmatrix}
=\frac{1}{\pi}\int_0^{2\pi} f(\theta)
\begin{bmatrix}\cos h\theta\\\sin h\theta\end{bmatrix}d\theta,\quad h\ge1.
$$

- **等距采样（AFT）** 在 $\theta_j=2\pi j/N_t$ 重构位移，计算每个样本的力，再做 Fourier 投影。`Nt > 2*H` 只保证能表示保留的位移谐波。尖锐接触力可能含有更高频率，甚至整个接触段都落在相邻采样点之间。
- **事件积分（event integration）** 先找[开闭相位](../nhp/forces/events.py)，摩擦还需定位粘滑切换。每段使用对应力律，分段计算上面的积分。这一步沿已给定的周期波形积分，不需要从初始时刻逐步求解运动方程。`aft.force_history(X)` 仍返回采样时程。

### 手算与代码核对

取 $x=\cos\theta$，$g=1/2$，$k=6$。接触发生在 $-\pi/3<\theta<\pi/3$（按周期取模），占整个周期的三分之一。对这段积分得到

$$
F_0=\frac{6}{2\pi}\int_{-\pi/3}^{\pi/3}
(\cos\theta-1/2)\,d\theta=\frac{3\sqrt3}{\pi}-1,\qquad
F_{c,1}=2-\frac{3\sqrt3}{2\pi},\quad F_{s,1}=0.
$$

若给位移加上微小常值 $a_0$，接触区内的力增加 $6\,da_0$。端点力为零，移动端点对一阶导数没有贡献，因此 $\partial F_0/\partial a_0=6/3=2$。在项目根目录运行下面的代码即可核对。

```python
import torch
from nhp.forces import Gap
from nhp.forces.projection import projection_for

q = torch.tensor([[0., 0., 1., 0.]], dtype=torch.float64)
for rule in ("aft", "event"):
    for method in ("ad", "analytic"):
        gap = Gap(DOF=(0,), g=0.5, k=6., integration=rule)
        aft = projection_for(method)(Nh=2, Nt=4, Nf=1, force=gap)
        aft.process(q)
        F, J = aft.get_vector(), aft.get_jacobian()
        print(rule, method, F[0, 0].item(), F[0, 2].item(), J[0, 0, 0].item())
```

| 积分方式 | 平均力 | 基频余弦力 | 平均力对位移直流项的导数 |
| --- | ---: | ---: | ---: |
| 四点采样 | 0.750000 | 1.500000 | 1.500000 |
| 事件积分 | 0.653987 | 1.173007 | 2.000000 |

四个样本只有 $\theta=0$ 处进入接触，采样力依次为 $3,0,0,0$。两种微分方式在各自的积分规则下都给出表中结果。这个例子说明，切换微分方式无法消除采样误差。

## 5. 切线与响应灵敏度

在当前力律下，非线性力对频率没有显式依赖。固定其他变量求偏导可得

$$
J=R_q=A+F_{N,q},\qquad R_\omega=A_\omega q-F_{E,\omega},
\qquad R_p=F_{N,p}.
$$

[自动微分](../nhp/forces/auto/projection.py) 沿 PyTorch 计算图求导，[手动微分](../nhp/forces/analytic/projection.py) 直接计算局部偏导再装配。上例的 `get_jacobian()` 只给出 $F_{N,q}$，加上线性矩阵才是 Newton 使用的 $J$。事件相位由 $G(\theta_*,p)=0$ 确定时，两条路径都依据

$$
\frac{d\theta_*}{dp}=-\frac{G_p}{G_\theta},\qquad G_\theta\ne0.
$$

间隙力的一阶导数中端点项消失，二阶导数仍需要交点运动。摩擦粘着时的偏置也会随前一次切换相位改变。擦边时 $G_\theta$ 接近零，灵敏度可能很大，甚至不存在。

沿光滑的平衡支，设 $\alpha,\beta$ 取频率或力参数，且 $J$ 可逆。对恒等式 $R(q(\alpha),\alpha)=0$ 求导得到

$$
Jq_\alpha=-R_\alpha,\qquad
Jq_{\alpha\beta}=-\big[(D_\alpha J)q_\beta+D_\alpha R_\beta\big],\qquad
D_\alpha=\partial_\alpha+q_\alpha\cdot\nabla_q .
$$

每个灵敏度方向都复用同一个切线矩阵。[`response_derivatives`](../nhp/harmonic/balance.py) 包含外力的频率变化，通用二阶响应在 AD 路径上用组装切线的中心差分，在解析路径上用方向导数。[sensitivity.py](../nhp/analysis/sensitivity.py) 计算响应与波形峰值灵敏度，已计入频变外载的一、二阶导数。对随转速平方变化的不平衡激励，求频率灵敏度时必须保留 $F_{E,\omega}$。

## 6. 共振峰与稳定性分别回答什么

**共振寻峰（resonance tracking）** 关注固定参数时，某阶幅值如何随频率变化。用 $P$ 提取目标自由度、目标阶的余弦和正弦系数，令 $\Phi=\lVert Pq\rVert^2/2$。在正则平衡点求解

$$
R=0,\qquad Jv=-R_\omega,\qquad
g=\frac{d\Phi}{d\omega}=(Pq)^T Pv=0.
$$

驻点还需满足 $d^2\Phi/d\omega^2=g_qv+g_\omega<0$ 才能由曲率确认严格局部峰。`peak_curvature` 返回的是 $\Phi$ 的曲率。波形绝对峰值 $\max_\theta|x(\theta)|$ 包含所有谐波，通常与单阶幅值不同。频率折点附近 $J$ 可能奇异，弧长法能继续跟踪频响时，$v=q_\omega$ 仍可能无法定义。

**Hill 稳定性（Hill stability）** 关注周期解受到微扰后是否偏离原轨道。令 $\delta x=e^{\lambda t}u(\omega t)$，其中 $u$ 周期为 $2\pi$。记 $\mathcal D$ 为 Fourier 坐标中的时间微分算子，在各阶重复使用 $C,M$，得到

$$
\big[J+\lambda(C+2M\mathcal D)+\lambda^2M\big]U=0,\qquad
\rho=e^{\lambda 2\pi/\omega}.
$$

[stability.py](../nhp/analysis/stability.py) 去掉直流正弦占位，筛选 $2n$ 个物理代表指数。任一 $\operatorname{Re}\lambda>0$ 表示失稳，全部小于零表示指数稳定。接近零时应加密谐波和采样再判断。当前 Hill 实现适用于瞬时位移决定的力，拒绝带历史的摩擦元件。分析这类摩擦还需要包含内力状态的周期返回映射。
