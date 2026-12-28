# Petrov & Ewins · 接触、滑移与分离

[会议版 GT2002-30325](https://doi.org/10.1115/GT2002-30325) · [期刊版 2003](https://doi.org/10.1115/1.1539868) · [期刊原文，第 369–371 页](https://hal.science/hal-04433199/file/Petrov2003.pdf)

论文 *Analytical Formulation of Friction Interface Elements for Analysis of Nonlinear Multi-Harmonic Vibrations of Bladed Disks* 的图 2–8 共含两个独立系统。这里重算方程 (35)–(36)，保留正弦和余弦、补偿和不补偿预载的结果。图 9–11 使用 92 个叶片的有限元模型，缺少可重建其动态刚度和接口的原始数据，未复算。

## 如何运行

在仓库根目录执行。第一条重算所有工况，第二条读取已保存系数、重新定位图 8 峰值并绘图。

```powershell
python -m papers.2003_friction_interface.run --jobs 4
python -m papers.2003_friction_interface.run --report-only
```

[模型与扫频](cases.py) · [提取峰值](run.py) · [绘图](plots.py) · [原文读数](paper.csv) · [逐点对照](results/comparison.csv) · [全部曲线](results/curves.csv) · [迭代记录](results/iterations.csv)

本次计算得到 44 条独立轨迹、16,307 个延拓点。图中空心圆取自先前按期刊版坐标刻度估读的峰点，图 8 的两个频率取自正文。以此前选定的预载、相位和响应定义比较，**37 个峰点读数均在各自的估读容差内**。其中包含跨图重复的工况。连同其他解释共有 59 条对照，见 CSV 的 `selected` 列。读图误差包含线宽和宽峰定位误差，这个比较只覆盖选定的读数，不能证明整条曲线或论文未公开的求解设置完全一致。

## 方程 (35) 与投影

单自由度系统满足

$$
\ddot x+0.4\dot x+40x+f_n=100\sin\theta+F_0,\qquad \theta=\omega t .
$$

沿用论文的十阶截断，令 $x=a_0+\sum_{h=1}^{10}(a_h\cos h\theta+b_h\sin h\theta)$。每个接触状态区间 $I_j$ 上用相应的分段力律投影。例如

$$
F_{n,h}^{c}=\frac{2-\delta_{h0}}{2\pi}
\sum_j\int_{I_j} f_{n,j}(\theta)\cos(h\theta)\,d\theta .
$$

力元采用事件积分和解析切线。512 个采样点用于重构时程，力的投影边界由事件决定。扫频保留折返次序，平衡残差按 $\max(1,\|F_l\|_\infty)$ 缩放，容差 $10^{-9}$。保存的 `residual_inf` 是缩放前的无穷范数。各 `.npz` 的 `branch` 依次存放频率、未缩放残差、校正次数及按阶次、余弦/正弦、自由度排布的系数。直流正弦位保留为零。

原文写作周期最大位移。这里取 $\max_\theta |x|$，先在 1024 个相位上找候选最大、最小值，再用三轮 Newton 校正 $x_\theta=0$。另存有符号的最小、最大值。若只取正峰，零间隙的大刚度曲线会被严重低估。图 6 单独比较谱幅。

## 图 2–3 · 单边弹簧

取 $f_n=k_y[x-g]_+$，其中 $[s]_+=\max(s,0)$。负间隙下静态压紧力非零，叠图取 $F_0=k_y[-g]_+$，使平衡位置在 $x=0$。这是依据低频响应作出的解释。直接按印刷式令 $F_0=0$ 的结果保留为 `_printed`。例如 $g=-5,k_y=120$ 时，峰频从不补偿的 8.7823 变为补偿后的 9.8806 rad/s，原图约 9.93。

![图 2，不同间隙和两个线性极限](results/fig02.png)

$g=5$ 时从高频全分离线性解降扫。最困难的 $g=0,k_y=2.4\times10^6$ 在低频有密集折返，直接从低频起步无法稳定穿过。先固定 $\omega=20$ rad/s，将 $k_y$ 从 5 以 40 个对数等距点增至目标值，每步以上一解初始化，再用加权伪弧长降扫到 0.75 rad/s。本次接受 2,159 点，频率增量变号 28 次。变号统计只表明曲线折返，稳定性需另行判断。

| $k_y=2.4\times10^6$ | 论文估读 $(\omega,A)$ | 本次计算 $(\omega,A)$ |
| --- | --- | --- |
| $g=5$ | 11.28，33.8 | 11.3210，33.7379 |
| $g=0$ | 12.34，34.9 | 12.3888，34.6284 |

![图 3，正间隙、零间隙和负间隙下的刚度扫描](results/fig03.png)

这里的刚度比达到 60,000，且十阶位移主峰仍低于分离系统峰频的两倍。事件积分提高了给定位移波形下力投影的精度，无法消除十阶截断误差。窄脉冲峰力仍应增加谐波阶数或独立做时域校验。

## 图 4–7 · 规定法向载荷

令 $N=[N_0+a\sin(\theta+\phi)]_+$。粘着时 $f_n=30(x-z)$ 且滑块位置 $z$ 保持不变，滑动时 $f_n=\pm0.3N$，分离时 $f_n=0$。周期解要求切向力首尾闭合。

图 4 按正文取 $\phi=0$。在给定七档预载中，$N_0=600$ 的主峰最低，约 9.156。这是离散工况比较，未作连续预载寻优。

![图 4，固定调制幅值，改变静载](results/fig04.png)

正文使用正弦，图 6 图注给出余弦。图 5–7 采用与该图注一致的 $\phi=\pi/2$ 叠图，保留 $\phi=0$ 作对照。图 5 并未明示这个相位。当 $a=3200$ 时，余弦的主峰为 38.664，正弦仅为 8.433，原图约 38.4。改变相位使粘滑、分离相对外激励的时刻发生变化。

![图 5，固定静载，改变调制幅值](results/fig05.png)

图 6 分别绘制 $|a_0|$ 和 $\sqrt{a_h^2+b_h^2}$。基波峰值约 12.885，直流幅值峰值约 2.241，二者对应不同频率。

![图 6，直流到十阶谐波的幅值](results/fig06.png)

图 7 上图按弧长追踪，下图另用 0.05 rad/s 的固定频率步长从 0.75 扫至 12，每次用上一个成功解热启动，缩放容差为 $10^{-10}$。间隙工况 222/226 点收敛，8.20 至 8.35 rad/s 的四点失败。正弦和余弦摩擦各 226/226 点收敛。原文没有逐步初值与步长记录，迭代次数仅用于本程序的收敛诊断。

![图 7，响应与定频 Newton 迭代](results/fig07.png)

## 图 8 · 方程 (36) 的两个自由度

$$
\begin{aligned}
\ddot x+0.4\dot x+40x+f_x &=100\sin\theta,\\
\ddot y+0.4\dot y+80y+N &=100\sin\theta+F_0,\qquad N=[300+40y]_+ .
\end{aligned}
$$

切向参数沿用 $k_x=30,\mu=0.3$。库中的法向元件返回 $N-300$，因此以额外直流载荷 0 表示 $F_0=300$，以 $-300$ 表示印刷式 $F_0=0$。分别在 5.5–8.4 和 9–12 rad/s 取两方向主峰，再在相邻延拓点间用定频重求解细化峰频。

| 自由度 | 原文峰频 (rad/s) | 补偿后峰频 / 幅值 | 不补偿峰频 / 幅值 |
| --- | --- | --- | --- |
| 切向 $x$ | 6.98 | 6.97957 / 8.99165 | 6.52407 / 13.63452 |
| 法向 $y$ | 10.31 | 10.30732 / 25.24139 | 10.15488 / 28.53202 |

![图 8，两自由度系统静载补偿与不补偿对照](results/fig08.png)

## 八叶盘叶冠扩展 · 单独改变摩擦系数，观察粘滑与分离

按期刊版式 (12)、(14)、(15)、(17) 分段投影摩擦和法向力。图 8 展示法切耦合，本例分开观察两个频带，未要求在同一测点重现双峰。

固定预压 2.276475 N，μ 从 0、0.1、0.3 到 0.6，首峰依次为 52.31、23.42、6.78、8.91 µm。μ = 5 是全粘极限检查。另在 2800 Hz、μ = 0.3、0.05 N 下，分离和滑移各占周期的 36.74% 和 55.11%。滞回环面积与频域耗能单独核对。

叶冠对照按 GT2002-30325 会议稿的图号和 PDF 页序定位。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2003_friction_interface.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。

## 从几何过盈求预载

三自由度教学模型可直接运行 `python -m papers.2003_friction_interface.stiffness --continuous`。在 106 Hz 固定频率下，沿[刚度路径](../../docs/shroud_stiffness.md)穿过两处折点，对比三根的耗能。

运行 `python -m papers.2003_friction_interface.normal_shooting` 进行[无摩擦时域复核](../../docs/normal_shooting.md)。运行 `python -m papers.2003_friction_interface.mixed` 对照[超大刚度的反力回代](../../docs/mixed_reaction.md)。

在单周期解的乘子穿过 −1 后，运行 `python -m papers.2003_friction_interface.period_doubling --orders 6 14 30 62 82`。用[双周期轨道及半频响应](../../docs/period_doubling.md)检查追踪到的多解能否由另一套时间离散重现。

运行 `python -m papers.2003_friction_interface.period_four --orders 12 28 60 124 252`，查看[四周期响应的狭窄稳定区间](../../docs/period_four.md)，对照时域传播与谐波平衡给出的开闭时序。

恢复摩擦后，运行 `python -m papers.2003_friction_interface.friction_shooting --extra 5 1 3 7 --until 1e4`。用[事件射击与闭合状态对齐](../../docs/friction_shooting.md)检查重复解和高刚度多解，再用[中央差分重放](../../docs/friction_replay.md)检验冲量、耗能和稳定性。

运行 `python -m papers.2003_friction_interface.friction_boundary --refine`，由两端独立追踪每周期四次闭合的轨道，比较[刚度折点与翻转边界](../../docs/friction_boundary.md)。

[装配与复核](installation.py)先求静态接触力和剩余间隙，再从总位移和增量位移两种坐标独立求振动响应。见[装配方程与刚度导数对照](../../docs/shroud_installation.md)。运行 `python -m papers.2003_friction_interface.installation --harmonics 7 --continuous`，改用 `--stiffness` 可比较同一条峰在固定过盈和固定预载下的灵敏度。

运行 `python -m papers.2003_friction_interface.fit_sensitivity` 比较[装配形状的两种导数](../../docs/fit_sensitivity.md)。加入 `--unloaded`，只移动静态没有压力的节点对，检验振动时的重新接触。
