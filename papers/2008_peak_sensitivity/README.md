# 2008 · 沿共振轨迹计算接触参数灵敏度

E. P. Petrov, [Method for Sensitivity Analysis of Resonance Forced Response of Bladed Discs With Nonlinear Contact Interfaces](https://doi.org/10.1115/GT2008-50481)。

**此处验证论文式 (9)–(10) 的方法。** 论文只有工业叶盘算例，三种模型均缺少可组装的扇区矩阵或对应的频响函数、界面映射、激励向量和观测自由度。故采用 [2006 年原文振子](../2006_direct_resonance/README.md) 检验共振频率和峰值对接触参数的导数。这里所有数值均为该振子的解。

| 论文图 | 物理对象 | 本例覆盖 |
|---|---|---|
| 1–5 | 21,555 自由度叶下阻尼器扇区的频响、峰值与法向载荷灵敏度 | 在单接触振子上执行同类求解 |
| 6–10 | 73,245 自由度叶根接头的间隙及接触参数效应 | 仅核对方法和所缺输入 |
| 11–15、16–19 | 162,708 自由度围带扇区的过盈、间隙及两个共振区 | 仅核对方法和所缺输入 |

## 共振定义及导数

令 $y=P_hQ$ 选出指定自由度第 $h$ 阶余、正弦分量，$A_h=\Vert y\Vert$。令 $G=A_h^2/2$。固定 $p$，求解

$$
R(Q,\omega,p)=0,\qquad G_\omega=y^\top y_\omega=0,\qquad G_{\omega\omega}<0.
$$

这里 $\omega,p$ 的偏导数都沿平衡流形求取。只要 $R_Q$ 非奇异且峰不退化，就可以消去系数增量，直接得到

$$
\frac{d\omega_*}{dp}
=-\frac{y_p^\top y_\omega+y^\top y_{\omega p}}
{y_\omega^\top y_\omega+y^\top y_{\omega\omega}},
\qquad
\frac{dA_h^*}{dp}=\frac{y^\top y_p}{A_h}.
$$

[计算代码](run.py) 选取 $h=1$、$N_0=300\ldots600$、$\mu=0.3$、$k_t=30$ 和 $a=100$，保留直流和前十阶。先校正第一个峰，再沿 $N_0$ 延拓，每点对 $N_0,\mu,k_t$ 分别求导。下排绘制 $(p/\gamma)d\gamma/dp$。恒压 Jenkins 力律中 $\mu,N_0$ 只以乘积出现，所以这两条归一化灵敏度曲线重合。

~~~python
from nhp import PeakTrack
from papers.peak_support import damper, peak_sensitivity

problem = damper(loss=True)
track = PeakTrack("n0", 300, 600, 6.85, arc_len=.05, weight=.1, weight_p=.01)
for point in track.solve(problem):
    case = problem.with_parameters(n0=point.parameter)
    s = peak_sensitivity(case, point.frequency, point.coefficients, "n0", harmonic=1)
~~~

从仓库根目录运行 `python -m papers.2008_peak_sensitivity.run`。共取得 65 个峰点，最小基频幅值 $8.963269$，对应 $N_0=442.789905$、$\omega=7.405034$ rad/s。该目标和全周期有符号最大位移不同。27 个扰动检查点将参数分别改变 $\pm0.01\%$，重新定位驻点。频率和幅值导数的最大绝对差分别为 $6.22\times10^{-8}$、$1.59\times10^{-6}$ 以内。

![共振频率与基频响应的参数灵敏度](results/peak_sensitivity.png)

[195 组灵敏度](results/sensitivities.csv) · [中心差分复解](results/checks.csv) · [基频最小值](results/harmonic_optimum.csv)

## 八叶盘叶冠扩展 · 让峰频随参数移动，再求峰值导数

用式 (9)–(10) 的增广方程，同时更新响应和峰频。会议稿与 2009 期刊版属于同一研究线。

31 档预压、4 个参数分别求峰频和峰幅导数，并在选定点正负扰动后重新寻峰。峰幅对预压的导数过零给出局部最优的候选位置，还需验证变号和两侧峰高。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2008_peak_sensitivity.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
