# 为什么梯度算得准，交换叶片却选错了？

在 [Rotor 67 的面压力模型](rotor_transfer.md) 上，第 10 片控制原排列的最大响应。解析微分和 PyTorch 自动微分对 22 个刚度系数给出的峰高梯度相对差不到 $10^{-13}$。若直接按这个梯度选择两片交换，会选第 8、10 片，预测峰高从 81.21 降至 62.13 μm。**重算得到 81.18 μm，控制叶片已变成第 13 片。** 逐对重算选出第 12、19 片，最大响应为 70.72 μm，由第 20 片控制。这里只交换给定的名义刚度偏差，未改变几何、质量或气动系数。

[窄带求解](../nhp/fem/band.py) · [行波矩阵和峰值导数](../nhp/fem/mistuning.py) · [排列筛查](../research/mistuning/arrangement.py) · [换位复核](../research/mistuning/peak_gradient.py)

## 1　同一把尺子

使用 TD‑45 的转速、热态、EO2 激振、损耗 $\eta=0.01$ 与常复气动反馈。22 个空间阶次各保留 18 个质量归一坐标。对给定排列 $\delta$ 和频率 $f$（Hz），求复位移

$$
Zx=b,\qquad Z=D-(2\pi f)^2 I,\qquad
D=(1+i\eta)K(\delta)+A,\qquad y=Cx .
$$

$C$ 每行提取一片叶尖的轴向响应。目标是指定频带内的 $\max_{j,f}|y_j|$。比较三个量时要分清网格。原文失谐 50 点中最大值在 517.76 Hz，重算为 80.86 μm。筛查 503.76 至 553.76 Hz 的 251 点，最大值在 518.16 Hz。校正到局部驻点，得到 518.148908 Hz 和 81.21233 μm。后两者没有增加厂商图的有效数字。

## 2　把远离共振的坐标消去

每换一次排列都要更新刚度。直接法每频点分解一次 396 阶复矩阵。极点法对每个排列做一次非厄米特征分解。第三种方法只对非共振块做一次分解，再对每个频率求解 22 阶方程。

令 $s=(2\pi f)^2$，$c,r$ 分别为 $s$ 区间的中心和半宽，$t=(s-c)/r$。按空间阶次各取第一个坐标放入 $L$，其余放入 $H$。令 $w=[1,x_L^T]^T$，

$$
B=D_{HH}-cI,\quad B X_0=[b_H,-D_{HL}],\quad
B X_{i+1}=r X_i,\quad
x_H\approx\sum_{i=0}^p t^i X_i w .
$$

把近似式同时代回低阶方程与测点，离线计算 $D_{LH}X_i$ 和 $C_H X_i$。在精确算术下，保留方程的残差为零，消去方程的余项为 $r t^{p+1}X_p w$，故可逐点计算其范数与 $\|b\|_2$ 的比值。近似失效时 `solve` 显式报错。把遗漏的共振坐标移回 $L$ 或缩小频带后再试。余项小无法保证病态系统的位移误差也小，仍要与直接解及物理坐标比较。

原排列，251 频点，$p=6$。CPU 单线程、复双精度，每法预热一次，按正反顺序交替三轮。每种方法都从同一组已组装的矩阵开始，计入分解和全部输出，不含一次性读入、静力与降阶。该轮准备耗时 139 s。计时过程中还有独立研究进程，机器为 Intel Core Ultra 9 290HX Plus，Python 3.11、NumPy 2.4.6、SciPy 1.17.1。

| 方法 | 最短 / 中位 / 最长，s | 22 叶复响应与逐频直接解的相对差 |
|---|---|---:|
| 逐频分解 | 3.359 / 3.367 / 3.777 | 基准 |
| 非正规极点展开 | 0.358 / 0.385 / 0.401 | $4.91\times10^{-12}$ |
| 六阶窄带凝聚 | 0.050 / 0.054 / 0.055 | $1.91\times10^{-11}$ |

凝聚路径的中位时间约为直接法的 1/62、极点法的 1/7。重建全部 396 个坐标后，逐频代回原降阶矩阵的最大相对残差为 $1.30\times10^{-10}$ 以内。该加速比只覆盖这个已降阶的频带。更多共振族、变频外力、变频反馈或黏性阻尼会改变适用条件。`tests/test_condensed_band.py` 特意将一个近极点留在消去块，检查程序会拒绝错误近似。

## 3　不对搜索过程求导

选定一片叶及一个孤立的光滑局部峰，取 $a=|y_j|$，$S=a^2/2$，$S_f=0,\ S_{ff}<0$。下标 $d$ 代表任一叶片相对刚度分量。按 Petrov 的隐式微分思路，

$$
\frac{df_*}{dd}=-\frac{S_{fd}}{S_{ff}},\qquad
\frac{da_*}{dd}=\frac{S_d}{a}.
$$

保持降阶基、气动、载荷、损耗和工作点不变。写 $u=8\pi^2 f$，$Z_d=(1+i\eta)K_d$，则

$$
Zx_f=u x,\quad Zx_{ff}=8\pi^2 x+2u x_f,\quad
Zx_d=-Z_d x,\quad Zx_{fd}=u x_d-Z_d x_f.
$$

`blade_peak` 只分解一次当前 $Z$，用多右端项求全部刚度列。对叶片 $j$ 的复输出，$S_{ff}=|y_f|^2+\mathrm{Re}(\bar y y_{ff})$，$S_{fd}=\mathrm{Re}(\bar y_d y_f+\bar y y_{fd})$。自动微分独立组装行波矩阵，对实幅值连续求导两次。在驻点处 $a_f=0$，两种峰频公式相同。

~~~python
from nhp.fem.mistuning import blade_peak
from research.mistuning import reduction, rotating
from research.mistuning.peak_gradient import autograd_peak

part, d, feedback = rotating.prepare("pardiso", mapped=True)
basis, v = reduction.reduce(part, len(d), solver="pardiso", steps=4)
matrix = feedback.project(part, v)
p = blade_peak(basis, d, -2, 0.01, 9, (517.76, 518.76), feedback=matrix)
df, da = autograd_peak(basis, matrix, d, 9, p.hz)
print(p.hz, 1e6*p.amplitude, 0.01*df[9], 1e4*da[9])
~~~

代码叶片号从零开始。若只给第 10 片加一个百分点的相对刚度，线性近似预测峰频增加 1.052 Hz，峰高减少 2.238 μm。`damplitude` 原单位是 m 每单位相对刚度，换成 μm 每百分点乘 $10^4$。

在同一个已求出的峰，解析和自动微分均重建矩阵并计算 22 个峰高及 22 个峰频导数。独立中心差分用 $10^{-6}$ 的刚度增量分别重找同一片叶的峰，共 44 次局部校正。差分调用完整的 `blade_peak`，也支付了每次求导的开销。CPU 单线程、双精度、预热一轮后交替五轮。

| 方法 | 第一轮实验中位数 | 另一次独立建基后中位数 | 峰频梯度 / 峰高梯度相对差 |
|---|---:|---:|---:|
| 解析 | 52.2 ms | 53.1 ms | 基准 |
| 自动微分 | 62.1 ms | 48.8 ms | $3.3\times10^{-14}$ / $7.0\times10^{-14}$ 以内 |
| 重寻峰中心差分 | 8.81 s | 8.79 s | $8.5\times10^{-10}$ / $1.8\times10^{-9}$ 以内 |

两轮耗时排名发生翻转，尚无依据断言解析路径对这一矩阵总是更快。这里的 AD 只对光滑复线性方程求导，和多接头事件积分的计算图不同。

## 4　何时必须重扫

22 片中有 209 种偏差不同的叶对。对每一对，令 $\Delta$ 为交换后的偏差向量减去原向量，按 $\delta+\lambda\Delta$ 试算。用 $a_*+\lambda a_d^T\Delta$ 预测。每组重新扫 2501 点，取幅值最高的两片叶，分别按含峰区间校正。再以极点展开独立扫 5001 点，对每片叶的每个可见局部峰校正，同时检查两个端点。

| 换位差比例 | 换控制叶的组数 | 预测增减方向相反 | 峰高预测 RMS 误差，μm |
|---:|---:|---:|---:|
| 0.01 | 0 | 0 | 0.00251 |
| 0.1 | 0 | 3 | 0.24767 |
| 1 | 43 | 62 | 8.28226 |

复核全部 627 组，两法控制叶片一致，幅值最大差小于 $2.4\times10^{-9}$ μm。相同的有限采样仍可能漏过极窄共振。中间比例是数学扰动，只有比例 1 才是整片对换。完整换位中，即便将 43 次换叶全部归为方向错误，至少另有 19 次在控制叶不变时预测失效。局部导数也会受曲率和同一片叶上不同局部峰的竞争影响。用梯度研究小扰动，用重扫比较有限换位。这个名义刚度模型未考虑重新配平、叶片装配公差、非线性摩擦或非周期平衡，不能直接给出实机安装顺序。

## 5　复算

先按[原包说明](../research/full_annulus/td45.md)准备数据，并设置 OpenBLAS、MKL 和 OpenMP 各一线程。小型测试无需厂商数据。`--mapped` 采用面质心模型。省略时使用最早的旋转模型，`--solid-tie` 只切换热态结构版本。

~~~bash
python -m unittest tests.test_condensed_band tests.test_wave_mistuning tests.test_wave_feedback
python -m research.mistuning.arrangement --solver pardiso --mapped --count 100 --timing
python -m research.mistuning.peak_gradient --solver pardiso --check
~~~

将 `--count` 换成 `100000` 可加做固定偏差集合的十万次随机排列。前四行是原序、镜像、排序、低高交错。随机抽样允许重复，不代表真实制造分布。`--output research/mistuning/results/local.npz` 只写入新的本地文件。
