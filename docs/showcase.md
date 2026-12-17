# 三个进阶算例，怎样判断一条曲线可靠

[主页](../README.md) · [微分与计时](derivatives.md) · [求解器算法](algorithms.md) · [结果快照](../demo/results/reference/README.md)

下面是本库的教学算例。图中每条频响按延拓顺序连接，不能先按频率排序。Petrov 原文模型及其复算范围另见[论文目录](../examples/README.md)。

| 要检查的量 | 计算方法 | 交叉核验 |
|---|---|---|
| 碰摩峰频、峰上稳定性 | `PeakSearch.trace`、Hill 谱 | 同步圆轨道方程与旋转系变分 |
| 短接触的平均力、同频多解 | 分段 Fourier 积分和伪弧长 | 同一波形的 Gauss 积分、反向扫频后增刚度 |
| 刚度灵敏度、稳定边界 | 隐式求导与折点方程 | 双侧扰动重算与时域周期变分 |

## 1　碰摩峰值和失稳为什么能同时出现

![频响、峰值轨迹和临界摩擦系数](../demo/results/reference/rub_peaks/figure.png)

[二维转子](../demo/rub_peaks.py)的两个方向质量均为 2 kg，阻尼为 80 N·s/m，线性刚度为 60,000 N/m。间隙 $g=100$ μm，定子接触刚度 $k_c=80{,}000$ N/m。不平衡量 $U$ 输入单位为 g·mm，乘 $10^{-6}$ 转为 kg·m。旋转激励为 $U\omega^2[\cos\theta,\sin\theta]^T$。

各向同性、固定摩擦方向下，同步圆轨道可写作 $x+iy=Z e^{i\theta}$，$R=|Z|$。将径向接触力与切向摩擦力写成复数，得到独立的标量验证式

$$
D=K-M\omega^2+iC\omega+k_c(1+i\mu)[1-g/R]_+,\qquad R|D|=U\omega^2.
$$

在正则峰处 $R_\omega=0$，故可固定 $R$ 对 $|D|^2/\omega^4$ 求频率偏导。令 $a=K+k_c(1-g/R)$、$b=\mu k_c(1-g/R)$，全周接触时有

$$
(2Ma-C^2)\omega^2-3Cb\omega-2(a^2+b^2)=0.
$$

函数 `circular_peak` 消去频率，独立求出半径。`PeakSearch` 从谐波平衡方程求驻点，并在两侧相隔 0.05 rad/s 的位置重新求解。这里基频幅值等于圆轨道半径。虚线是改变外载或摩擦系数得到的受迫峰轨迹，区别于自由振动的骨干曲线。

```python
from demo.rub_peaks import SEARCH, rotor, rotating_growth

model = rotor(80, 0.70, derivatives="ad")
p = SEARCH.solve(model, 200)
print(p.frequency, p.amplitude * 1e6, rotating_growth(p.frequency, p.amplitude, 0.70))
```

输出约为 200.088968 rad/s、121.022034 μm、$+14.49404$ s⁻¹。峰的左右幅值都低于峰值，轨道受扰动后却会发散。稳定性由变分方程判定。在随转坐标中，令 $J$ 表示平面内正转 90°，用 $\partial_t+\omega J$ 代替时间微分。全周碰摩的接触切线为 $k_c(I+\mu J)\operatorname{diag}(1,1-g/R)$，可直接对四维状态矩阵求特征值。这个校验依赖同步圆轨道假设。

- [扫频](../demo/results/reference/rub_peaks/sweeps.csv)采用 $H=3$、64 个相位点，两个面板共用一个参考工况，合计 9 条独立曲线、1,457 点。`Rub` 用采样投影，轨道半径恒定，没有短时开闭。
- [峰表](../demo/results/reference/rub_peaks/peaks.csv)含 71 条不平衡量扫描记录、52 条摩擦系数扫描记录，交点在两条路径分别记录。临界 $\mu=0.375094842$ 来自旋转系增长率的零点，再由 Hill 谱核查。标记只判定峰上轨道。
- 分别用 `analytic` 与 `ad` 复算，峰频最大绝对差 $8.53\times10^{-14}$ rad/s。主页的 4,096 点[计时算例](derivatives.md)使用不同截断和采样数，耗时不能套用到本图。

## 2　三个高刚度限位如何产生五组解

![超大刚度频响和三个局部接触脉冲](../demo/results/reference/stiff_stops/figure.png)

[三质量链](../demo/stiff_stops.py)用 SI 单位。每个质量块都可能触碰自己的单侧限位。

$$
M=I_3,\quad C=5.5 I_3,\quad
K=\begin{bmatrix}6000&-2000&0\\-2000&8500&-2500\\0&-2500&11000\end{bmatrix},
\qquad g=10^{-3}(1,0.65,0.45)^T.
$$

$$
M\ddot x+C\dot x+Kx+f_N(x)=(1.5\sin\omega t,0,0)^T,\qquad
f_{N,i}=k_c[x_i-g_i]_+.
$$

**先穿过折点，再取截面。** 在 $k_c=10^{12}$ N/m、$H=5$ 下，从 40 和 41.5 rad/s 两个初值开始。用 $\|\Delta z\|^2=\|10^3\Delta q\|^2+(0.035\Delta\omega)^2$ 度量弧长，使米制位移与频率项具有相近的数值尺度。`secant=True` 通过前两个点确定切向朝向和下一步的初始长度，校正用现有切平面与球面算法。每个接受点都保留在[扫频表](../demo/results/reference/stiff_stops/sweeps.csv)中。

主曲线经过四次频率折返，在 96 rad/s 截面上得到五个解。对每次穿越，取相邻频率中较近的一点，用 $R_q q_\omega=-R_\omega$ 预测，再以至多 0.02 rad/s 的局部增量做定频 Newton 校正。直接从单个线性解出发无法覆盖这五个初值。这里只报告已找到的五组解，未判定它们的稳定性。

**再从另一侧验证。** 同一大刚度下，从高频往下直接扫曾在接触切换处用尽缩步次数。反向核验改为从 $10^{10}$ N/m、130 rad/s 出发，向下扫到 40 rad/s，再对五个截面解分别把刚度按 $10^{10},10^{11},10^{12}$ 递增。两条路径在 $H=5$ 的 15 个基频幅值上最大绝对差小于 $1.2\times10^{-10}$ mm。该设计利用局部初值，未改变 Newton 收敛容差来接受失败点。

| 降频路径上的交点 | 第一质量块基频幅值，mm | 第二质量块，mm | 第三质量块，mm |
|---|---:|---:|---:|
| 1 | 0.604615 | 0.287456 | 0.386263 |
| 2 | 0.776955 | 0.667836 | 0.438170 |
| 3 | 0.288558 | 0.678156 | 0.464487 |
| 4 | 1.282138 | 0.828101 | 0.543510 |
| 5 | 1.354840 | 0.881250 | 0.556169 |

**单独验证接触积分。** 用[保存的五行系数](../demo/results/reference/stiff_stops/section.csv)，不重新迭代即可检查最后一组解。系数按谐波、余弦与正弦、自由度排列。`f_time` 是采样时程，`get_vector` 返回平衡方程实际使用的 Fourier 系数。

```python
import numpy as np
from demo.stiff_stops import build

p = build()
q = np.loadtxt("demo/results/reference/stiff_stops/section.csv", delimiter=",")[-1]
p.aft.process(p.coefficients(q))
print(p.aft.f_time.mean(dim=1))
print(p.aft.get_vector()[0, :3])
```

用相位序号 $s=1024\theta/(2\pi)$ 表示积分端点，三个接触窗分别为 $[426.079,426.706]$、$[469.233,469.861]$、$[491.247,491.812]$。没有任何整数落入其中。图右每行纵轴独立缩放，数字标出局部加密重构的近似峰力。三个平均力分别为 3.39470、2.32426 和 0.59671 N。把相同的接触窗交给 16 点 Gauss–Legendre 求积，便可独立核对区间内积分。两者共用事件端点，因此无法独立检查漏根。

**最后检查截断。** `--refine` 在较低刚度下用 $H=9$ 重新扫频，再在同一截面增加刚度。直接沿用五阶的扫频设置做九阶高刚度扫频曾在切换处停止，九阶结果仅用于截面比较。第 5 组第一质量块幅值从 1.35484 降至 1.28577 mm，约降低 5.1%。这说明离散残差虽小，仍不能据此认定波形或峰力已经随谐波阶数收敛。

[检查表](../demo/results/reference/stiff_stops/checks.csv)包含两阶截断、三档刚度、五组解和三个限位。全频段延拓用解析微分。两套后端以相同截面初值校正，再在同一系数上比较平衡切线 $R_q$。90 行中，系数最大绝对差小于 $7.7\times10^{-13}$ m，切线相对差小于 $1.7\times10^{-10}$，平均力与分段 Gauss 积分最大差小于 $2.7\times10^{-10}$ N。

## 3　从刚度灵敏度到中性稳定边界

![两自由度耦合振子的灵敏度与折点](../demo/results/reference/branch_stability/figure.png)

[耦合立方振子](../demo/branch_stability.py)取 $M=\operatorname{diag}(1,0.75)$，$C=0.075 I$，$K=\begin{bmatrix}3&-1\\-1&1\end{bmatrix}$。弹簧相对位移为 $b^Tx$，$b=(1,-1)^T$，内力 $kb(b^Tx)^3$，$k=1$。驱动力为 $(F\sin\omega t,0)^T$。用七阶谐波、128 点采样，目标量 $A$ 是相对位移的基频幅值。

令 $Pq$ 提取相对位移的基频余弦和正弦系数。固定频率，在正则点解线性系统

$$
J=R_q,\quad Jq_k=-R_k,\quad A=\|Pq\|_2,\qquad
A_k=\frac{(Pq)^T(Pq_k)}{A}.
$$

当 $J$ 在折点奇异时，固定频率灵敏度可能无界。图中对 6 个稳定性切换处各略去两个夹点，保留 [975 个灵敏度](../demo/results/reference/branch_stability/branches.csv)。沿 31 档外载，以上一档的解为初值，对每个折点直接校正

$$
R(q,\omega,F)=0,\qquad Jv=0,\qquad v^Tv=1.
$$

`fold` 使用 $D_q(Jv)$ 的方向二阶导数。最终 [62 个折点](../demo/results/reference/branch_stability/folds.csv)均通过近零增长率核验。对本分支，折点和稳定性边界重合。其他系统也可能通过倍周期或准周期分岔失稳。

在 $F=0.175$、$\omega=2.22$ rad/s 处，用单周期变分矩阵 $\Phi(T)$ 的最大特征值模计算 $\log\rho(\Phi(T))/T$，同时用 $k\pm10^{-5}$ 重求响应。[三组对照](../demo/results/reference/branch_stability/checks.csv)中，Hill 与时域增长率最大差约 $2.34\times10^{-8}$，刚度灵敏度与中心差分最大差约 $3.42\times10^{-11}$。三组初始状态来自截断 HB 轨道，单周期状态闭合误差最大约 $2.11\times10^{-7}$。

## 复算与扩展

```bash
python -m demo.rub_peaks --derivatives analytic --no-show
python -m demo.rub_peaks --derivatives ad --no-show --output demo/results/rub_peaks/ad
python -m demo.stiff_stops --refine --no-show
python -m demo.branch_stability --no-show
python -m demo.branch_stability --derivatives ad --no-show --output demo/results/branch_stability/ad
```

本例的非线性力与载荷定义在脚本中，复用 `nhp` 求解器和统一绘图。三自由度例子同时计算两种截面导数，省略 `--refine` 可跳过九阶核验。七组独立计时见[微分基准](derivatives.md)。叶片有限元计划从[结构矩阵与接触映射](fem.md)开始，目前没有真实叶片 FE 复算结果。
