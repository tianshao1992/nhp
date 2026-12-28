# 分离前的力已经很小，为什么切线还会有误差？

[开闭弧力积分](jenkins_open.md) · [解析切线](../nhp/forces/jenkins_open_tangent.py) · [自动核验](../tests/test_jenkins_open_tangent.py)

在叶冠接触点脱离前，切向力幅值随摩擦圆一起收缩。若只计算力，把最后 $\varepsilon$ 弧长略去的误差至多为 $O(\varepsilon^2)$。求灵敏度时，**力的方向可能同时对输入变得非常敏感**。反向滑移的算例中，同一截断给切线留下约 $4.5\times10^{-7}$ 的误差。下面说明如何区分端点运动与方向变化，以及为什么要单独核验二者。

## 1. 在固定相位求导

沿用[开闭接触定义](jenkins_open.md)。每点三行实系数 $q=(k_n x_n,k_t x_1,k_t x_2)$，顺序为直流、各阶余弦与正弦，均未乘面积份额。取实 Fourier 基行 $B(\theta)$，定义

$$
N=P+Bq_n,\qquad R=\mu N,\qquad E=(Bq_1,Bq_2)^\mathsf T,\quad N>0.
$$

这里 $P$ 为预载，$\mu$ 为摩擦系数。对每条闭合弧 $[a,b]$ 单独计算，分离时切力为零。设 $\delta$ 表示**固定物理相位**下对输入的一阶变化，撇号表示相位导数。简单零点满足

$$
\delta a=-\frac{\delta N(a)}{N'(a)},\qquad
\delta b=-\frac{\delta N(b)}{N'(b)} .
$$

法向投影只需在闭合弧上投影 $\delta N$，因为边界的法向力为零。重接后若先粘着，则 $T=E+c$，$c=-E(a)$，所以

$$
\delta c=-\delta E(a)-E'(a)\delta a .
$$

漏掉最后一项会改变此后整段的切力导数。预载也会通过这条通路影响切向响应。

### 滑移段与粘滑切换

以 $u=(\cos\phi,\sin\phi)^\mathsf T$ 和 $t=(-\sin\phi,\cos\phi)^\mathsf T$ 表示滑移力方向和垂直方向。已知 $T=Ru$，$\phi'=t^\mathsf T E'/R$，$\lambda=u^\mathsf T E'-R'$。令 $\eta=R\,\delta\phi$，则

$$
\delta T=u\,\delta R+t\,\eta,\qquad
\eta'+\frac{\lambda}{R}\eta=t^\mathsf T\delta E'-\phi'\delta R .
$$

一条标量线性方程即可同时传递所有输入列。积分仍使用原轨迹的对数坐标 $z=\log((\theta-a)/(b-\theta))$，将上式右端和衰减项乘 $d\theta/dz$。先在固定 $\theta$ 求导，再用名义轨迹的 $z$ 积分，避免引入额外的相位平移。

- 粘着转滑移时，移动交点在垂直于 $u$ 的方向上速度相同，所以 $\eta=t^\mathsf T(\delta E+\delta c)$。
- 滑移转粘着时，$\lambda=0$，故 $T'=E'$。对 $c=T-E$ 求导时，切换相位的两项抵消，直接取 $\delta c=\delta T-\delta E$。
- 若重接后立即滑移，写 $r=R'(a)>0$、$\nu=\|E'(a)\|>r$、$u_0=E'(a)/\nu$、$\gamma=t_0^\mathsf T E''(a)/(\nu+r)$。利用 $u_0$ 和重接相位的变化，第一步取

$$
\eta(a+\varepsilon)=\varepsilon\frac{r}{\nu}
\left[t_0^\mathsf T\delta E'(a)-\gamma\delta R(a)\right]+O(\varepsilon^2).
$$

### 端点截断怎样补偿

实际角度积分使用 $a+\varepsilon$ 和 $b-\varepsilon$ 作为截断边界。若滑移段延伸到对应端点，实 Fourier 投影要分别减去 $T(a+\varepsilon)B(a+\varepsilon)\delta a$ 与加上 $T(b-\varepsilon)B(b-\varepsilon)\delta b$，再乘各列 Fourier 权重。截断宽度本身的变化与相邻尾段抵消。若端段为粘着，直接使用精确区间矩。

还剩下分离前最后一段的方向变化。令 $s=b-\theta$，固定 $s$ 的横向扰动为

$$
H=\eta+R\phi'\delta b,\qquad
H'+\frac{\lambda}{R}H
=t^\mathsf T(\delta E'+E''\delta b)-\phi'(\delta R+R'\delta b).
$$

这里 $H'$ 仍是沿名义相位求导。因 $\delta R(b)+R'(b)\delta b=0$，右端在简单分离点附近有界。若 $\lambda$ 存在正极限，令 $\kappa=\lambda(b)/|R'(b)|$，齐次项可按 $s^\kappa$ 衰减。当脱离前速度与切力方向相反时，$\kappa$ 可以远小于 1。为补回这一项，取

$$
\int_0^\varepsilon H(s)\,ds\ \simeq\
\frac{\varepsilon H(\varepsilon)}{1+\kappa}.
$$

将该量乘末端垂向 $t$、基行 $B(b)$ 及 Fourier 权重。实现沿用最后一个积分点估计末端方向，避免用 $E'(b)$ 的方向强行替换。该补偿是渐近近似，接近退化事件仍需加密核验。

## 2. 只改变端部补偿，和独立解析解比较

令 $\mu=1$、$P=0$、$N=\sin\theta$，取 $u=(\cos k\theta,\sin k\theta)^\mathsf T$ 与 $E=Nu-(\ell/k)t$。在 $[0,\pi]$ 内恰有 $T=Nu$、$\lambda=\ell$。脱离时 $E'(\pi)=(\ell-1)u(\pi)$，故 $\ell<1$ 时为反向速度。按 $\delta E=E$ 整体放大两切向输入，保持法向不变，有

$$
\eta'+\frac{\ell}{\sin\theta}\eta=k\sin\theta,\qquad
\eta=2k\tan^{-\ell}(\theta/2)\,
B_{\sin^2(\theta/2)}(1+\ell/2,1-\ell/2).
$$

此处 $B_x$ 为未正则化的不完全 Beta 函数。独立对 $t\eta$ 作向量求积，即可检验全部 Fourier 分量。以下用 $k=2$、H3、rtol 为 $10^{-10}$、panels 为 64。比较最大绝对误差，保留移动端点项，只开关横向尾段补偿。

| 滑移率 $\ell$ | 省略尾段 | 补偿尾段 |
|---:|---:|---:|
| 0.01 | $4.528\times10^{-7}$ | $3.49\times10^{-13}$ 以内 |
| 0.10 | $1.046\times10^{-7}$ | $8.5\times10^{-14}$ 以内 |
| 0.50 | $1.81\times10^{-10}$ | $9.1\times10^{-15}$ 以内 |

在 $\ell=0.01$ 时，直接对力做中心差分，步长从 $10^{-5}$ 依次减到 $10^{-8}$，对应误差约为 $3.20\times10^{-5}$、$3.07\times10^{-6}$、$5.28\times10^{-7}$、$4.37\times10^{-7}$。差分本身受到原力积分截断和相消误差影响。若只检查与最小步长差分的距离，可能反而接受省略补偿的结果。

另取 $\mu=0.5$、$N=\cos\theta$，单方向位移分别给出 $E_1=\sin\theta,\cos\theta,0.2\cos\theta,0.2\cos\theta+0.15\sin\theta$。法向与第一切向的 $14\times14$ 子块和[单切向事件解析导数](../nhp/forces/analytic/friction.py)的最大差小于 $8.4\times10^{-14}$。当 $\ell=300$，隐式刚性算例检验正齐次性 $Jq=F$，最大差小于 $10^{-12}$。

## 3. H8 叶冠固定轨迹核验

采用[同一叶冠模型和预载](jenkins_open.md)，EO4、2800 Hz、H3，先用 128 个返回间隔求平衡，再固定每个预载下的位移。只抽取一个周期内发生过分离的节点，按原序为每个预载重新设置 NumPy 随机种子 72，方向 $d$ 的各系数取独立标准正态样本。表中是 $Jd$ 和连续力中心差分的最大绝对差，步长作用在力单位的系数上。

| 预载 N | 分离点 / 总数 | 步长 $10^{-5}$ | 步长 $10^{-6}$ | 步长 $10^{-7}$ |
|---:|---:|---:|---:|---:|
| 0.080 | 16 / 16 | $5.79\times10^{-7}$ | $2.92\times10^{-8}$ | $4.53\times10^{-8}$ |
| 0.105 | 4 / 16 | $4.77\times10^{-7}$ | $2.44\times10^{-8}$ | $3.96\times10^{-8}$ |

两组均逐项核对了力、分离时间占比、是否滑移和闭合误差，与原始连续参考完全相同。0.120 N 下无分离节点，需改用全周期贴合切线。本表检验局部接触导数，不能据此推断整机灵敏度、稳定性或谐波截断误差。

## 4. 复用角度积分步，少解一次微分方程

基线保留角度轨迹的稠密输出，再单独用 DOP853 或 Radau 求解切线。每个切线子步都需要插值角度、计算基函数和衰减系数。而切线方程对所有输入列的衰减率相同，粘滑状态也已由角度轨迹确定，因此可以在原来的积分步内批量求解。

在 $z$ 坐标上写成 $\eta_z=-d\,\eta+r$，其中 $d=(d\theta/dz)\lambda/R$，$r$ 汇集所有输入列的非齐次项。取原步半宽 $h$、12 个 Gauss 节点 $\xi_i$ 及 Lagrange 基 $L_j$，令

$$
A_{ij}=\int_{-1}^{\xi_i} L_j(\xi)\,d\xi,\qquad
(I+hA\,\operatorname{diag}(d))Y=\mathbf{1}\eta_{\mathrm{in}}+h A r .
$$

[配点实现](../nhp/forces/jenkins_quadrature.py)一次求出每个积分步的两个系数 $G,D$，使得 $Y=G\eta_{\mathrm{in}}+D$。各步的 $12\times12$ 系统可以成批求解。随后只需按顺序传递

$$
\eta_{\mathrm{out}}=\eta_{\mathrm{in}}
+h\sum_i w_i(r_i-d_iY_i).
$$

同一组 $Y_i$ 直接投影到 Fourier 系数。法向零点、粘滑分段、起始条件和分离补偿均保持不变。代价是需要同时保存步内矩阵，峰值内存随步数和输入列数增长。

**原步能解好角度，并不保证能解好切线。** 以 $\eta_z=-37.5\eta$、$\eta(0)=1$ 为例，在 $[0,1]$ 只做一次 12 点配点，数值解仍然衰减，但末值绝对误差约 $3.18\times10^{-4}$。沿用相同的配点公式，按每步 $\Delta z\max|d|\le4$ 的目标细分到 10 步，全部 Gauss 节点误差低于 $10^{-10}$，末值误差低于 $10^{-15}$。实现先在原步估计最大值，需要细分时重新读取原角度的稠密输出。若加密后发现某步的该量仍大于 8，或要求的细分总数超过十万步，则显式报错。阈值是数值保护，不能替代实际加密检验。

### 同一固定轨道的精度和代价

将独立变分积分版本（提交 625f5f109bb883aafaa68634b9c865bd55c7e9a8，单独用 solve_ivp 求变分量）与配点版对照。每组先核对力、分离比例、滑移标记和闭合误差逐项完全相等，再计算所有局部块的最大元素差。计时仅含一次 open_tangent 调用，包含原力积分和切线，排除有限元装配、求平衡与后处理。两组 H8 取上节所有分离节点，强刚性取 $k=2,\ell=300$ 的一条合成轨道。

| 工况 | 独立积分中位数 s | 配点中位数 s | 中位数比 | 切线最大差 |
|---|---:|---:|---:|---:|
| H8，0.080 N，16 点 | 23.061 | 5.121 | 4.50 | $8.83\times10^{-13}$ 以内 |
| H8，0.105 N，4 点 | 5.860 | 1.311 | 4.47 | $5.14\times10^{-13}$ 以内 |
| 强刚性，1 点 | 2.229 | 0.730 | 3.05 | $1.01\times10^{-13}$ 以内 |

Windows，Core Ultra 9 290HX Plus，Python 3.11.18、NumPy 2.4.6、SciPy 1.17.1。OMP、MKL、OpenBLAS 线程环境变量均设为 1，低优先级进程，存在其他并发任务。先用 $\ell=0.01$ 的轨道预热两种实现，再交替先后顺序测三轮。速度比是这次测试中两组墙钟时间的中位数之比，不能直接套用到整条频响或其他处理器。

下面的代码在两个版本中均可运行。为便于复算，这里给出同一进程只测当前版本的写法。需要[公开 H8 网格](../papers/README.md)。

~~~python
from math import tau
from time import perf_counter
import numpy as np
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_open_tangent import open_tangent
from nhp.harmonic.jenkins import pairs
from papers.shroud import sectors, surface
from tests.test_jenkins_open import manufactured

def measure(q, law):
    times = []
    for _ in range(3):
        start = perf_counter()
        *outputs, blocks = open_tangent(q, law)
        times.append(perf_counter() - start)
    print(len(q), np.median(times), np.max(abs(blocks)))
    return outputs, blocks

law = Law(1, 1, 0, 1)
open_tangent(manufactured(1, 2, 0.01)[0][None], law)
measure(manufactured(1, 2, 300)[0][None], law)
frames, area, face = sectors(1)
maps = [frames[h % 2].direct(tau * 2800 * h) for h in range(4)]
model = surface(face, area, 0)
for P in (0.08, 0.105):
    law = Law(0.22, 0.10, P, 0.30, 128)
    orbit = model.solve(maps, law)
    q = pairs(orbit.displacement.reshape(4, -1)) * np.array([law.kn, law.kt, law.kt])[:, None]
    measure(q[orbit.opened > 0], law)
~~~

## 5. 使用方式与边界

~~~python
import numpy as np
from nhp.forces.jenkins import Law
from nhp.forces.jenkins_open_tangent import open_tangent
from nhp.forces.jenkins_tangent import preload_derivative

q = np.zeros((1, 3, 3))
q[0, 0, 1] = q[0, 1, 2] = 1
law = Law(1, 1, 0.2, 0.5)
force, opened, slipped, defect, blocks = open_tangent(q, law)
dF_dP = preload_derivative(blocks)
print(opened, slipped, blocks.shape, dF_dP[0, 0, 0])
~~~

对 $w=1+2H$，每点返回 $3w\times3w$ 局部块，输入和输出均按法向、切向一、切向二顺序展平。求位移切线时需右乘刚度，组装时再乘面积份额。静态预载已从法向输出扣除，所以固定 $q$ 的预载偏导为首列减去法向直流单位列。完全分离时块全零，预载偏导的法向直流仍为 $-1$。

该接口只接收发生分离的点。持续贴合、退化重接、已识别的擦边和无法分辨的事件显式报错。有限的事件检查仍可能漏掉极短区间，应同时检查相位平移、加密及独立参考。下列命令包含反向滑移、强刚性、多弧、单切向、预载及失败工况。H8 回归取混合接触中的一个分离节点，缺少网格或 scikit-fem 时跳过该项。

~~~bash
python -m unittest tests.test_jenkins_open_tangent tests.test_jenkins_open
~~~
