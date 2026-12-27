# 没有静态压力的叶冠区域，也会影响振幅吗？

[装配平衡](shroud_installation.md) · [静力求解与导数](../nhp/fem/preload.py) · [复算脚本](../papers/2003_friction_interface/fit_sensitivity.py) · [解析与有限元测试](../tests/test_shroud_installation.py)

**静态时开着的接头，在振动中可能再次碰到。** 在 NDCSI4 八叶盘的一个工况里，16 对节点的静态压力全为零，振动中却有 4 对发生滑移。将初始过盈统一增加一个小量，压力导数仍为零，轴向振幅导数却是 0.014492 μm/μm。只对装配压力求导会遗漏这个效应。

这是沿 Petrov 接触分离与参数灵敏度思路构造的替代算例。结构和激振沿用[叶冠模型](shroud_branches.md)。每次计算固定频率，考察两侧平均轴向位移的基波幅值 $A$，不重新寻峰。要比较的是给定装配形状下的两种微分过程，名义轨道完全相同。

## 1　先用静力平衡拆开预载和间隙

第 $i$ 个节点对面积权重为 $w_i$，实际弹簧刚度 $k_i=w_i k_n$。记自由过盈为 $\delta$，法向静态柔度为 $G$，装配压力合力为 $N_i$，正间隙为 $g_i$。压力和间隙满足

$$
N_i=k_i [\delta_i-(GN)_i]_+,\qquad
g_i=[(GN)_i-\delta_i]_+.
$$

压紧集合记为 $C$，开口集合记为 $O$。在接触集合不变时，定义对称矩阵 $S$，它唯一可能非零的块为
$S_{CC}=(G_{CC}+\operatorname{diag}(1/k_C))^{-1}$。记 $P_O$ 为只保留开口分量的对角投影。对几何变化有

$$
dN=S\,d\delta,\qquad dg=P_O(G\,dN-d\delta).
$$

结构的静态变形会把一个点的装配变化传到别处。只改一个自由间隙和只改一项静态压力是不同的边界条件。这里假定装配过程无切向摩擦，装配结束后以该构型为切向零位。结构矩阵、接触面方向和面积份额不随参数改变。

## 2　一次动态伴随，再做一次静态求解

采用增量坐标。周期平衡方程为 $R=q+\mathcal G F(q,P)-q_\mathrm{free}=0$。局部压力参数 $P_i=N_i/w_i$，法向相对位移的直流偏置为 $-g_i$。解转置方程 $R_q^\mathsf T\lambda=A_q$ 后，定义

$$
a_i=\frac{1}{w_i}\frac{\partial A}{\partial P_i},\qquad
b_i=-\lambda_{i,n,0}.
$$

下标 $n,0$ 指法向直流分量。负号来自 $q_\mathrm{free}$ 中的负间隙。于是

$$
dA=a^\mathsf T dN + b^\mathsf T dg,\qquad
\nabla_\delta A=S(a+G^\mathsf T P_O b)-P_O b.
$$

只让压力随装配改变时，得到 $Sa$。完整梯度可用同一静态矩阵乘一个向量求出，无须为每个参数分别重做动态求解。有限元场伴随通过逐谐波稀疏求解检查转置残差。与之对照，中心差分对每个方向分别装配正负两套新模型，用**总量坐标**重新求平衡，再独立回代结构位移、反力和功。

~~~python
from importlib import import_module
import numpy as np

example = import_module("papers.2003_friction_interface.fit_sensitivity")
s = import_module("papers.2003_friction_interface.stiffness")
frames, model = s.specimen()
joint = s.assemble(s.history.continuous(model, panels=16), s.OVERLAP)
case, grad, pressure_only, checks = example.fit_gradient(frames, joint)
direction = np.array([0.0, 1.0])
print(grad @ direction, pressure_only @ direction)
print(joint.static.step_limit(direction))
~~~

小算例只移动第二个接头的过盈。它在装配时没有压力，完整导数约为 −0.00050544，压力项为零。第一个输出的量纲为 μm/μm，最后一个为沿指定方向发生第一次静态切换的步长，单位 μm。

## 3　同一频率，逐项关闭间隙导数

采用原始 H8 网格，EO4，2800 Hz，H7，$k_n=0.22$ N/μm，$k_t=0.10$ N/μm，$\mu=0.30$。以面积加权均值为零、最大绝对值为一的径向坐标 $\xi$ 设定 $\delta_i=m+0.9\,\xi_i$ μm。比较方向 $d_i=1$ 和 $d_i=\xi_i-0.85$。后一方向是为了考察两项抵消而选择的试验方向。每次中心差分取 $\delta\pm0.0005d$ μm。

| $m$ μm | 静态开口对数 | 动态滑移对数 | 方向 | 只计压力 | 压力和间隙 | 独立差分 |
|---:|---:|---:|---|---:|---:|---:|
| −5 | 16 | 0 | 均匀 | 0 | 0 | 0 |
| −2 | 16 | 4 | 均匀 | 0 | +0.01449194 | +0.01449194 |
| −0.4 | 12 | 12 | 均匀 | +0.02041478 | +0.03383221 | +0.03383221 |
| −0.4 | 12 | 12 | 倾斜 | +0.00306222 | −0.00125266 | −0.00125265 |
| +0.45 | 4 | 16 | 倾斜 | −0.04090325 | −0.02766999 | −0.02766973 |

在 $m=-0.4$ 的倾斜扰动下，差分步长从 0.001 减至 0.0005 μm，误差从约 $2.79\times10^{-8}$ 减至 $6.96\times10^{-9}$。与二阶中心差分相符。符号改变只对这组参数成立。细分网格后采用各自的参考频率，结果如下。

| 每边细分 | 节点对 | 固定频率 Hz | 只计压力 | 压力和间隙 | 独立差分 |
|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 2800 | +0.00306222 | −0.00125266 | −0.00125265 |
| 2 | 49 | 2699 | −0.00088108 | −0.00506162 | −0.00506161 |
| 3 | 100 | 2676 | −0.00170447 | −0.00164305 | −0.00164305 |

各行分别检查同一个有限元模型内的导数。频率和空间离散都变了，不能从这些数估算纯网格收敛率。

## 4　保持每个静态接触力不变

专门选择只移动未受力区域的方向。设 $h=\nabla_\delta A$，对所有压紧点令 $d_i=0$，约束为 $\sum_i w_i d_i^2=1$。在开口区域内，最大化 $h^\mathsf T d$ 得到

$$
d_i=\frac{h_i/w_i}{\sqrt{\sum_{j\in O}h_j^2/w_j}},\quad i\in O.
$$

分母为零时，没有可分辨的一阶最优方向。只要没有压紧点重新打开或开口点闭合，整个向量 $N$ 保持不变。原网格该方向的静态切换步长为 0.05893 μm。以 $m=-0.4$ μm、步长 0.0005 μm 复算，每个模型各自求最不利方向。

| 节点对 | 只计压力 | 完整导数 | 重新装配差分 |
|---:|---:|---:|---:|
| 16 | 0 | 0.03085870 | 0.03085871 |
| 49 | 0 | 0.01833477 | 0.01833478 |
| 100 | 0 | 0.01733739 | 0.01733740 |

这个最大值针对小扰动和指定面积范数。它没有考虑加工误差的空间相关性，也不代表有限公差下的全局最坏响应。

## 5　哪些导数要拒绝

- **静态切换。** 沿方向 $d$，记 $\dot N=Sd$，$\dot g=P_O(G\dot N-d)$。取压紧点 $N_i/|\dot N_i|$ 和开口点 $g_i/|\dot g_i|$ 的最小值，略去零分母。这是任一侧最先改变接触集合的距离。静力导数内部的单点容差只检查该点自身。强耦合时，另一点可能先闭合。测试中 $G=[(1,10),(10,101)]$、$k=(1,1)$、$\delta=(1,5-2\times10^{-10})$，只动第一点时，第二点在约 $4\times10^{-11}$ 处先闭合。
- **动态切换。** 周期内曾分离的接头可能从一条闭合弧变成两条。逐点检查闭合弧数、是否曾滑移及相对名义轨道的距离。例子 $\cos\theta+\cos2\theta\pm10^{-4}$ 两侧都发生分离，闭合弧数却分别为 2 和 1。即便这些检查通过，也不能排除更细的粘滑次序变化或别的解支。
- **假粘着。** 三自由度 H3，刚度 192 N/μm，每弧 8 步。关闭检查时，第一点的伴随导数和中心差分都约为 −0.0087094053，结构残差为 $3.1\times10^{-13}$ N。可是[零端点切力条件](shroud_branch_resolution.md)给出的违例为 0.0927 N。新检查拒绝这条轨道。差分一致只能检验当前离散方程。

## 6　复算

~~~bash
python -m unittest tests.test_shroud_installation tests.test_shroud_peaks -v
python -m papers.2003_friction_interface.fit_sensitivity
python -m papers.2003_friction_interface.fit_sensitivity --unloaded
python -m papers.2003_friction_interface.fit_sensitivity --split 3 --solver pardiso --means -0.4 --steps 0.0005
~~~

最后一条可以改用细分 2，或追加 `--unloaded`。网格准备见[装配说明](shroud_installation.md)。原网格使用 SciPy，细网格用 oneMKL PARDISO，双精度、单线程。接触积分采用连续滑移，每弧基准为 64 个间隔，局部相对容差 $10^{-11}$。输出在本篇的 `results/fem/fit_sensitivity_*.csv` 和 `open_fit_*.csv`。保留静态切换距离、最大装配力变化、伴随残差和结构残差，复算同一配置会覆盖原表。
