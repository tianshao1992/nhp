# 2009 · 共振灵敏度的独立校验与波形峰扩展

E. P. Petrov, [Method for Sensitivity Analysis of Resonance Forced Response of Bladed Disks With Nonlinear Contact Interfaces](https://doi.org/10.1115/1.2969094)。

**复现范围为方法校验与扩展。** 期刊版的三组工业模型与 [2008 会议版](../2008_peak_sensitivity/README.md) 对应。图 1–5 为叶下阻尼器，图 6–10 为叶根，图 11–19 为过盈与间隙围带。未提供扇区矩阵、接触映射与激励测点输入，无法复算上述工业曲线。原文式 (9) 定义的是指定谐波幅值的驻点，会议版示例已按该条件校验。这里额外选择 [2006 图 7 的 Duffing 振子](../2006_direct_resonance/README.md)，检验不同观测量的峰值导数。

## 两重极值

$$
\ddot x+\frac{1.6}{\omega}\dot x+40x+kx^3=50\sin(\omega t),\quad
\gamma(\omega,k)=x(\theta_*,\omega,k),\quad x_\theta(\theta_*)=0.
$$

取周期内有符号最大值。只保留基频时，$\gamma=A_1$，与论文的指定谐波极值一致。增加高阶后，求 $\gamma$ 关于激励频率的峰值。沿平衡解求导，在孤立相位极大点有

$$
\gamma_{\omega p}=x_{\omega p}
-\frac{x_{\omega\theta}x_{p\theta}}{x_{\theta\theta}},\qquad
\frac{d\omega_*}{dk}=-\frac{\gamma_{\omega k}}{\gamma_{\omega\omega}},
\qquad \frac{d\gamma_*}{dk}=\gamma_k .
$$

$p$ 可取 $\omega$ 或 $k$。第二项包含波形峰相位移动，不能仅对固定时刻的位移求导。

## 独立检验

1. **单谐波闭式解**。仅保留直流和一阶，在奇对称周期支上
   $A_*=50/1.6=31.25$，
   $\omega_*=\sqrt{40+3kA_*^2/4}$，
   $dA_*/dk=0$，
   $d\omega_*/dk=3A_*^2/(8\omega_*)$。
2. **重新寻峰**。沿基频相位截面超越接近竖直的频率分支。对 $k(1\pm10^{-3})$ 独立重算各自的峰，计算中心差分。频率图中的横轴为 $k$，第二排叉号为差分结果。
3. **适用范围**。相位截面改善了寻峰的条件数。随后使用的隐式频率导数仍要求 $R_Q$ 可逆，恰好处在折点时不能直接套用。

~~~python
from papers.peak_support import cubic_peak, peak_sensitivity

problem, omega, q, residual = cubic_peak(3, harmonics=10)
derivatives = peak_sensitivity(problem, omega, q, "k")
~~~

从仓库根目录运行 `python -m papers.2009_peak_sensitivity.run`。18 档 $k$，两种截断共 36 组。频率、峰值导数与复解差分的最大绝对差分别约为 $2.13\times10^{-6}$ 和 $1.58\times10^{-6}$。$H=10,k=30$ 时 $d\omega_*/dk=2.482765$，$d\gamma_*/dk\approx2.20\times10^{-5}$，极小的幅值导数应同时检查绝对和相对差异。

![两种截断阶数的频率、峰值与灵敏度](results/peak_sensitivity.png)

[完整数据、驻点斜率、曲率与残差](results/peak_sensitivity.csv) · [计算脚本](run.py)

## 八叶盘叶冠扩展 · 间隙、过盈与同频三解

图 11–19 的 92 叶盘在过盈下有开离软化，在间隙下有闭合硬化。这里专门检查第二频带的法向相对运动，沿弧长延拓并校正同频交点。

±0.31 N 的弯曲方向相反。正预压 0.31 N、3240 Hz 下，24 模态 H5 的三组法向基幅为 1.568、3.168、19.291 µm。同频的单叶轴向基幅却只在 0.797–0.848 µm 内。三个交点不等于搜索了所有孤立支。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2009_peak_sensitivity.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
