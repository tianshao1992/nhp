# 2004 · 固定频率下直接延拓接触参数

E. P. Petrov, [Method for Direct Parametric Analysis of Nonlinear Forced Response of Bladed Discs With Friction Contact Interfaces](https://doi.org/10.1115/GT2004-53894)。

**复现范围为算法验证。** 论文图 1–2 给出 92 叶片整盘和扇区模型，单扇区有 162,708 个自由度。图 3–6 研究叶下阻尼器，图 7–9 研究围带。缺少扇区质量、刚度、阻尼矩阵，接触映射、行波激励和观测向量，无法恢复这些图中的真实位移。下面用 2005 年论文式 (53) 的振子检查等价的定频扫参步骤。

## 问题和计算

令 $\theta=\omega t$，$Q$ 为实傅里叶系数。在每个给定 $\omega$ 下，以接触参数 $p$ 取代扫频中的频率未知量。$t_s$ 表示前一步得到的单位切向量，$z_{\mathrm{pred}}$ 为弧长预测点。

$$
R(Q,p)=A(\omega)Q+F_N(Q,p)-F_L=0,\quad
t_s^\top (z-z_{\mathrm{pred}})=0,\quad z=(Q,p).
$$

校正器用 $[R_Q\; R_p]$ 和弧长约束组成方阵。遇到折返时保留步序。脚本在每个接受点用前一点作初值，锁定参数再进行一次普通 Newton 求解，逐点对照。

| 对应原文主题 | 验证输入 | 可核查量 |
|---|---|---|
| 图 3–6 阻尼器 | $M=1,C=0.4,K=40$，外力 $100\sin\theta$，$\omega=7$ | 分别改变 $N_0=150\ldots900$、$\mu=0.1\ldots0.7$、$k_t=10\ldots55$。其余参数为 $300,0.3,30$ |
| 图 6 全黏极限 | $\omega=5,N_0=10^4$，改变 $k_t$ | $A=100/\sqrt{(40+k_t-\omega^2)^2+(0.4\omega)^2}$ |
| 图 7–9 间隙影响 | $\omega=5$，单侧弹簧 $30[x-g]_+$，$g=-10\ldots10$ | 全周期有符号最大位移，未建围带摩擦几何 |

从仓库根目录运行 `python -m papers.2004_direct_parameters.run`。核心调用如下。

~~~python
from nhp import ParameterSweep
from papers.peak_support import damper

branch = ParameterSweep("n0", frequency=7, start=150, probe=160, stop=900,
                        endpoints=True).solve(damper())
~~~

本次五条曲线共 335 点。弧长解与定参数复解的最大位移差小于 $8\times10^{-10}$。两者共用同一投影核，全黏闭式解提供独立校验。详见 [数据表](results/parameters.csv) 和 [脚本](run.py)。

![五组定频参数延拓与直接复解](results/parameters.png)

## 八叶盘叶冠扩展 · 固定频率，直接延拓接头预压

图 7–9 对比间隙、过盈和摩擦影响。用带符号的预压统一表示两端，直接求参数路径，保留弧长顺序。

在 2700、2750、2800、2840 Hz 从 −0.5 扫至 8 N，共 558 个校正点。负值代表间隙。滑移耗能随预压呈非单调变化，定频响应的极值和共振峰轨迹对应不同问题。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2004_direct_parameters.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
