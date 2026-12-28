# 两条每周期闭合四次的解，能否绕过刚度折点相连？

[上一章的摩擦射击](friction_shooting.md) · [追踪脚本](../papers/2003_friction_interface/friction_boundary.py) · [回归测试](../tests/test_friction_boundary.py)

**能。** 在本章的三自由度算例中，从 $10^4$ N/μm 出发，H1 和 H5 的两个初值分别引出一条周期轨道。各自降低刚度，改变延拓参数后可以从一条走到另一条。两者在一个激励周期内都经历四次闭合。此处没有把周期变为四倍，[四周期响应](period_four.md)讨论的是另一个问题。

## 1　为什么改用响应幅值

沿用 106 Hz、摩擦系数 0.30、双切向摩擦及法向分离。第二斑块全开，第一斑块每次闭合先粘后滑。自然参数法用上一点的六个状态作初值，在新的刚度 $k$ 下解 $G(X,k)=P(X,k)-X=0$。先导试验按等对数步长从 10000 走到 1291.55 N/μm。两支在下一步 1136.46 都失败。一支迭代离开了全开截面，另一支闭合残差约 0.006。仅凭失败不能认定物理解消失。

在折点处，$\Phi=P_X$ 有一个乘子等于 $+1$，因此 $G_X=\Phi-I$ 奇异。减小刚度步长只能更接近折点。将 $k$ 也作为未知数，令 $p=\log(k/(1\ \mathrm{N/μm}))$，固定第一斑块法向基频幅值 $A$，有

$$
\begin{bmatrix}
P(X,e^p)-X\\
\displaystyle\frac1\pi\left|\int_{\theta_0}^{\theta_0+2\pi}
B_n x(\theta)e^{-i\theta}\,d\theta\right|-A
\end{bmatrix}=0 .
$$

上式的最后一行由同一次事件积分累计。只要幅值沿曲线的切向导数非零，增加这一行就有机会恢复局部可逆性。本例的上支还有幅值极值，因此仅在刚度折点附近采用幅值延拓。

| 做法 | 结果 | 还需检查 |
|---|---|---|
| 两端分别递减刚度 | 都到达 1292 N/μm，得到不同振幅 | 这一步不能判断两支是否相连 |
| 保持第一支的相位截面，逐步增加幅值 | 刚度先降至约 1283.9932，再升回 1292 N/μm | 检查方程残差、切力功与闭合数 |
| 循环平移四个闭合事件并逐项比对 | 与从另一端独立追踪的周期状态相符 | 检查激励相位、位移及速度，避免仅凭相同幅值认定同一解 |

## 2　怎样区分折点与翻转

计算 $d_+=\det(I-\Phi)$ 和 $d_-=\det(I+\Phi)$。沿幅值切面搜索 $d_+=0$，沿第一支的刚度截面搜索 $d_-=0$。每次求根都重求周期轨道。最后检查最近乘子到 $+1$ 或 $-1$ 的距离，且要求 $|\rho-1|\le 10^{-5}$。折点另需满足刚度低于两侧节点。程序拒绝没有括区或有多个候选的情形。

| 位置 | 基幅 μm | 默认刚度 N/μm | 加密刚度 N/μm |
|---|---:|---:|---:|
| 刚度折点，乘子 $+1$ | 0.17500867 | 1283.993192 | 1283.993189 |
| 翻转边界，乘子 $-1$ | 0.14357270 | 4651.207806 | 4651.207882 |

默认每侧包含 17 个刚度点，折点附近另做 12 个幅值步。加密后为 33 个刚度点和 24 个幅值步，同时收紧积分和乘子差分设置，见[精度参数](friction_shooting.md)。两次在对端对齐四个闭合事件的最大分量差分别为 $1.12\times10^{-11}$、$9.95\times10^{-14}$。每个射击点除求根外，还要对 12 个扰动状态重新找事件。

在这些采样及边界检验下，H1 启动一侧的局部稳定段约为 $1283.9932<k<4651.2079$ N/μm。H5 启动的另一侧所检查的点均不稳定。这里的 H1、H5 只标识初值来源，最终方程不再截断谐波。符号变化法可能漏掉成对穿越、相切或极窄的失稳窗口。复乘子对越过单位圆时，两项行列式还可能都不变号。看到 $-1$ 穿越也不能直接给出倍周期子支的稳定性。

## 3　再用独立差分核对分类

在折点两侧各固定一个幅值，得到相应刚度，再在相同刚度下用[冲量补偿的中央差分](friction_replay.md)重求周期解。另外在翻转边界两侧各取一个刚度。表中均为谱半径。

| 截面 | 事件法 | 8192 步 | 32768 步 | 131072 步 |
|---|---:|---:|---:|---:|
| $A=0.1747$，$k=1284.35982$ | 0.81584 | 0.77655 | 0.83982 | 0.77814 |
| $A=0.1753$，$k=1284.33796$ | 1.10158 | 1.10502 | 1.09930 | 1.10770 |
| $k=4600$ | 0.97387 | 0.96525 | 0.94693 | 0.95619 |
| $k=4700$ | 1.02265 | 1.01965 | 1.02118 | 1.01442 |

四个截面的稳定分类一致。谱半径误差没有单调下降。131072 步的差分扰动也由 $10^{-6}$ 改为 $10^{-7}$，这一列是联合复查。差分给出相同分类，只支持边界两侧的判断，不能把表中六位小数都解释成已由第二种方法独立确认。

## 4　复算

~~~bash
python -m unittest tests.test_friction_boundary tests.test_friction_shooting -v
python -m papers.2003_friction_interface.friction_boundary
python -m papers.2003_friction_interface.friction_boundary --refine
~~~

输出位于本篇 `results/fem/friction_boundary.csv` 和 `friction_boundary_fine.csv`。`arm` 为自然参数段，`bridge` 为幅值延拓段，`fold` 和 `flip` 为校正后的两个边界。复算差分时采用以下代码，最后一列把步数改为单元素元组 `(131072,)`，并把 `fb.Replay(k).solve` 对应的差分扰动改为 `1e-7`。

~~~python
from importlib import import_module
import numpy as np
fb = import_module("papers.2003_friction_interface.friction_boundary")
phase = np.pi
fold = [-.486921, -.666199, -.738398, -.052942, -.027823, -.019119]
flip = [-.384470, -.639480, -.737414, -.036686, -.025464, -.019157]
for target in [0.1747, 0.1753, 4600, 4700]:
    if target < 1:
        x, row = fb.at_amplitude(fold, phase, 1284, target, refine=True)
        k = row["kn"]
    else:
        k = target
        x, row = fb.Events(fb.Replay(k), panels=96, rtol=1e-12, tail=1e-7).solve(flip, phase, 5e-7)
    print(target, k, row["normal_um"], row["radius"], row["fold_det"], row["flip_det"])
    for steps in (8192, 32768):
        try:
            u, check = fb.Replay(k).solve(x, phase, steps, eps=1e-6)
            print(steps, check["radius"], check["normal_um"], max(abs(u-x)), check["switches"])
        except ArithmeticError as exc:
            print(steps, exc)
~~~

本节使用 CPU 单线程双精度。这里只验证两条高刚度响应在当前范围内相连。它们和每周期闭合三次的解是否经其他切换相连，仍要另行追踪。
