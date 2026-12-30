![nhp](docs/figures/nhp-resonance.png)

# nhp · 非线性振动的谐波平衡求解器

**[进入 NHP 研习室](docs/academy/index.html)**　下载仓库后用浏览器打开 `docs/academy/index.html`，通过 131 节讲义、25 个可调实验和 293 项算例入口学习求解器。无需启动服务器。[使用方法及复核](docs/academy/README.md)

**Nonlinear Harmonic Balance in PyTorch**　[English](README.en.md) · [更新日志](CHANGELOG.md) · [四本入门教程](demo/tutorials/README.md) · [14 本基础算例](demo/basics/README.md) · [叶冠摩擦与 CPU/GPU 实测](research/benchmarks/README.md) · [工业算例下载与测试](research/benchmarks/industrial/README.md) · [算例解析](docs/showcase.md) · [图解入门](docs/README.md) · [数值实验](docs/methods/README.md) · [论文逐图对照](papers/README.md) · [探索中的算例](research/README.md)

**大型系统求解**　[RTX 3090 与 A40 单卡复测](research/benchmarks/gpu_validation/README.md)从三维弹性多重网格、分区 Schur 迭代和摩擦接触扫参出发，给出固定版本的复算命令、千万自由度测试和内存预算。

**同一套方程，70 Hz 和 80 Hz 都有三个周期解。为什么沿主支扫频，在 70 Hz 只能找到一个？**

`nhp` 从 $M,C,K$、激励和非线性力出发，用谐波平衡和伪弧长延拓追踪频响、共振峰与稳定边界。新力律可先用 **PyTorch 自动微分**，批量扫参可换成**手推解析微分**。两者共用平衡方程和求解器。[七组精度与速度对照](docs/derivatives.md) · [从零搭建一个模型](docs/README.md)

## 01　四质量立方弹簧，怎样找到孤立环？

![70 Hz 的孤立环和 80 Hz 的主支折返，以及十阶出现的新折返](docs/figures/cubic_isola.png)

[Wang 等（2022）第 4.1 节](https://doi.org/10.1007/s12206-022-0108-8) 的四质量模型中，**70 Hz 的另外两个解位于橙色孤立环上，80 Hz 的三个解都在主支上。** 缩小主支的延拓步长也无法到达孤立环。

`CubicSearch` 把单个立方弹簧的基波方程凝聚为一元三次方程，逐一核对主支遗漏的根，再从遗漏解出发延拓。独立符号消元确认本例单谐波模型在正频率上共有四个折点。

升到十阶，孤立环在 **63.6541–73.6937 Hz**。独立的多起点计算也找到了 70 Hz 的三个解。高阶仍可能有额外分支。[算法实验与实算图](docs/methods/08_cubic_isola.ipynb) · [算例 Notebook](demo/04_cubic_isola.ipynb) · [算例代码](demo/cubic_isola.py) · [原文图 5–10 与表 2](papers/2022_cubic_isola/README.md) · [NACLab 与两种搜索路线](docs/cubic_isola.md)

## 02　摩擦、接触与分离，为什么切向有两个峰？

![单个质量的切法向运动、单边预压弹簧和 Jenkins 摩擦滑块](docs/figures/contact_model.png)

[Petrov 与 Ewins（2003）图 8](papers/2003_friction_interface/README.md)的两个方向受同相激励。采用预载补偿，法向压力 $N$ 决定切向摩擦上限。粘着时滑块位置 $z$ 保持不变，滑移时 $T=\pm\mu N$，分离时 $T=N=0$。

$$
\begin{aligned}
\ddot x+0.4\dot x+40x+T&=100\sin\omega t,\qquad T=k_x(x-z),\\
\ddot y+0.4\dot y+80y+N-[N_0]_+&=100\sin\omega t,\qquad N=[N_0+k_y y]_+ .
\end{aligned}
$$

![四参数频响和峰线。第三列用灰虚线方框标出全分离，用深色点线三角标出全粘](docs/figures/contact_peaks.png)

**固定扫频范围 5.3–12.4 rad/s，沿四个参数追峰。** 每列五条彩线对应五档频响，蓝色为共同基准。深色线连接校正后的受迫基频峰。光滑峰采用 [Petrov（2006）](https://doi.org/10.1115/GT2006-90147) 的驻值条件，尖峰用双侧斜率检验。红色虚线标出负预载下的失稳段和小摩擦下额外出现的失稳峰。

| 切向刚度 $k_x$ | 法向刚度 $k_y$ | 预载 $N_0$ | 摩擦系数 $\mu$ |
|---|---|---|---|
| 2–160，24 档 | 5–180，23 档 | −1200 至 4000，102 档 | 0.02–1.00，25 档 |

**第三列的切向低频峰和法向峰从全分离一直追到全粘。** 灰虚线方框对应初始间隙 $g=30$，用 $N_0=-k_y g=-1200$ 表示。深色点线三角对应 $N_0=4000$，完全贴合且全周期粘着。橙线 $N_0=1200$ 的法向频响已与全粘重合，切向仍会滑移，主峰幅值只有 **13.66**，全粘时为 **29.89**。

![预载全程追峰。下排放大负预载下的失稳段和全粘前的五个尖峰](docs/figures/preload_peaks.png)

两条主峰各追到 102 个点，切向次峰只在 −947 至 845 的 61 档检出。接近频率折点时，`PeakSearch.solve_arc` 沿弧长求峰。右下角放大了进入全粘前的 **5 个尖峰**。[预载边界与峰线校正](docs/showcase.md#把峰线追到分离和全粘两端)

**为什么第二列需要反向延拓？** 当 $k_y=180$，从低频扫到上限时只到达低幅支。固定在 12.4 rad/s 增加刚度，从高幅解反向扫回同一频窗，才能看到 **12.15897 rad/s 的法向峰和 12.27273 rad/s 的切向峰**。图中两段曲线分别绘制。

四列合计 **171 个独立工况、477 个局部峰**。十阶解析微分与自动微分的最大峰频差为 $4.85\times10^{-12}$ rad/s，见 [算例解析](docs/showcase.md)。[运行 Notebook](demo/01_contact_peaks.ipynb) · [扫频与追峰代码](demo/contact_peaks.py) · [独立专题，低预载双分离](docs/contact_wide.md)。

## 03　三自由度，三个刚度达 $10^{12}$ N/m 的限位

![三质量链、耦合弹簧及各自的单侧限位](docs/figures/stiff_stops_model.png)

每个质量只在越过自身间隙后承受接触力。取 $g=(1,0.65,0.45)^\mathsf{T}$ mm，$f_{n,i}=k_s[x_i-g_i]_+$。对同一条五阶频响支从 40 扫到 130 rad/s，经过四次折返，在 **96 rad/s** 截面校正出五个不同的解。

![三自由度频响的五个交点和相邻网格点之间的接触脉冲](demo/results/reference/stiff_stops/figure.png)

右图放大第一质量基频幅值最大的解。**同一条位移波形**上，1,024 个等距相位点漏掉全部三段接触，事件积分给出平均力 **3.395、2.324、0.597 N**。换一条延拓路径也能找回五个解。把截断从五阶加到九阶，最大解的第一质量基频幅值仍下降约 5.1%。[运行 Notebook](demo/02_stiff_stops.ipynb) · [高刚度算例](demo/stiff_stops.py)

## 04　回到摩擦模型，哪一支会失稳？

**同一个激励频率，为什么能同时得到两种稳定响应？** 在 Petrov 的摩擦接触模型里，10.3 rad/s 对应三条周期解。低幅支始终接触，高幅支有约 43% 的时间处于分离，夹在两者之间的第三条支会放大扰动。

![两自由度摩擦分离模型的多值频响、带记忆增长率和四参数灵敏度](docs/figures/contact_sensitivity.png)

沿算例 02 的摩擦接触折返支，把 [2017 年的指数灵敏度](https://doi.org/10.1115/GT2017-64023)用于带滑块记忆的一周期变分。令 $P=2\pi/\omega$，单周期矩阵为 $\Phi$，最大增长率 $\sigma=\log\rho(\Phi)/P$。上排橙色虚线表示整条轨道失稳。灰色点划线展示直接使用周期切线时的偏差。

| 10.3 rad/s 的十阶解 | 法向基频幅值 | 分离占比 | $\sigma$（s⁻¹） | $\partial\sigma/\partial k_y$ | 判定 |
|---|---:|---:|---:|---:|---|
| 低幅支 | 6.8931 | 0% | −0.20000 | 0 | 稳定 |
| 中间支 | 15.6119 | 36.14% | +0.09406 | −0.02314 | 失稳 |
| 高幅支 | 24.1758 | 43.01% | −0.13645 | +0.07528 | 稳定 |

**增大法向刚度，对中间支和高幅支的局部影响相反。** 72 项导数与同支扰动重算的最大绝对差为 $9.81\times10^{-9}$。再做[独立时域射击](tests/test_contact_flow.py)，三组解共 12 个指数实部的最大绝对差从十阶的 $1.55\times10^{-4}$ 降至四十阶的 $2.36\times10^{-6}$ s⁻¹。

![法向分离分支、三组目标增长率轨迹及预载和接触刚度平面上的折点间距](docs/figures/contact_boundary.png)

按 [2018 年的目标增长率思路](https://doi.org/10.1115/GT2018-76545)，在 351 组预载与法向刚度下追踪两条法向边界。基准折点为 **10.259342 和 10.395811 rad/s**。两折点之间，失稳的中间支与稳定解共存。右图显示折点间距。双参数图只计算单次分离的法向正实乘子，未搜索倍周期、准周期或独立的切向边界。

[运行 Notebook](demo/03_contact_stability.ipynb) · [响应与指数灵敏度](demo/contact_sensitivity.py) · [双参数追踪](demo/contact_boundary.py) · [三例方程与核验](docs/showcase.md)

## 从方程到分支

同一个 `HarmonicBalance` 提供残差和导数。按研究问题选择[四组算法](docs/architecture.md)，也可以直接用 `from nhp import FrequencySweep` 等顶层入口。

| 要做什么 | 源码 | 入口 |
| --- | --- | --- |
| 给定初值求一个周期解 | [局部求解](nhp/local/) | `NewtonSolver`、`LMSolver` |
| 主支外是否有遗漏解 | [多解发现](nhp/discovery/) | `CubicSearch`、`multistart`、`deflate`、`homotopy` |
| 追踪解支，判定闭合与折返 | [分支延拓](nhp/continuation/) | `FrequencySweep`、`ParameterSweep`、`solve_loop`、`correct_fold` |
| 求峰频、导数与增长率 | [响应分析](nhp/analysis/) | `PeakTrack`、`PeakSearch`、`Sensitivity`、`Stability`、`contact_modes` |

[Petrov 扩展研究](research/README.md)从三个问题入手。为什么事件积分下仍会发散？不看扫频能找回摩擦分离的三解吗？降阶时只匹配柔度，能否找准共振峰？每项都有实算图、复核脚本和适用边界。

## 运行四个算例

推荐 Python 3.11。在仓库根目录运行，脚本将数据和图写入 `demo/results/`。四个 Notebook 保留源代码，文档插图可以直接阅读。

```bash
git clone https://github.com/tianshao1992/nhp.git
cd nhp
python -m pip install -e ".[demo,notebooks]"
python -m demo.cubic_isola --refine --no-show
python -m demo.contact_peaks --jobs 4 --no-show
python -m demo.stiff_stops --refine --no-show
python -m demo.contact_sensitivity --no-show
python -m demo.contact_boundary --no-show
```

只算一个主峰，可以先试下面几行。`trace` 的频率初猜用来选定局部峰，两套后端的结果都约为 **6.991385 rad/s、8.716122**。

```python
from demo.contact_peaks import trace

for backend in ("analytic", "ad"):
    peak = next(trace("mu", "x_main", backend, values=[0.30]))
    print(backend, peak["omega_rad_s"], peak["A1x"])
```

## 从 Petrov 的解析推导到自动微分

[Petrov 与 Ewins 的接触元件](https://doi.org/10.1115/1.1539868)按接触、分离、粘着和滑移的切换时刻分段投影非线性力。位移变化时，**积分区间也会移动**。对正则事件 $G(\theta_j,q)=0$，切换相位满足

$$
\frac{\partial\theta_j}{\partial q}=-\frac{G_q}{G_\theta}.
$$

`nhp` 把积分与求导拆成两个选择。固定其他条件，每次只改一个选项，就能判断误差来自接触投影还是导数实现。

| 选择 | 工作方式 | 适合的任务 |
|---|---|---|
| `integration="event"` | 定位开闭与粘滑事件，在各段上积分 Fourier 系数 | 短接触窗、摩擦分离、事件相位随参数变化 |
| `integration="aft"` | 等相位采样、求力、FFT 投影 | 光滑力、采样收敛检查 |
| `derivatives="analytic"` | 显式组装区间矩、移动端点项与粘着历史的导数 | 批量计算、核查推导、二阶方向导数 |
| `derivatives="ad"` | 将数值事件根接回 PyTorch 计算图，对区间投影与历史递推求导 | 验证新力律、交叉检查手推切线 |

**一个能手算的例子**　令 $$ x=a_0+\cos\theta $$，$f=10[x-0.5]_+$。在 $a_0=0$ 处，两个事件后端都得到平均力的二阶导数 $F_0''=20/(\pi\sqrt{3})\approx3.675526$。改用固定 1024 点采样，两者都得到零。平均力仅相差约 $2.9\times10^{-6}$，但固定采样下参与接触的点数在局部不变，一阶导数形成了阶梯。

![接触区间移动，一阶导数的采样阶梯，以及事件积分和固定采样在曲率上的差异](docs/figures/event_derivatives.png)

[运行闭式对照实验](docs/methods/07_event_derivatives.ipynb) · [摩擦的自动微分实现](nhp/forces/auto/friction.py) · [摩擦的手推实现](nhp/forces/analytic/friction.py) · [事件根与计算图的推导](docs/derivatives.md)

## 手动微分与自动微分，怎样选？

七个标准工况分别从线性初值求解。再固定同一组 Fourier 系数，比较非线性力切线 $J$ 和二阶方向导数 $D_vJ$。**七组 Newton 迭代次数逐组相同**。以下耗时为单线程 CPU 上完整定频 Newton 求解的中位数，单位 ms。

| 工况 | $J$ 相对差 | $D_vJ$ 相对差 | 手推解析 | PyTorch AD |
|---|---:|---:|---:|---:|
| 立方弹簧 | 4.65e-16 | 3.54e-16 | **6.31** | 17.45 |
| 间隙 $k=10$ | 6.98e-16 | 2.20e-15 | **12.35** | 38.10 |
| 间隙 $k=10^8$ | 6.65e-10 | 6.61e-10 | **23.13** | 64.70 |
| 恒预载粘滑 | 1.06e-15 | 3.39e-15 | **23.11** | 84.48 |
| 周期分离 | 6.98e-15 | 1.51e-13 | **29.19** | 88.38 |
| 切法向耦合摩擦 | 4.00e-15 | 3.11e-13 | **25.82** | 154.51 |
| 二维转子碰摩 | 1.97e-15 | 2.14e-15 | 220.91 | **78.33** |

**选型建议**　需要批量扫参时，先测一次目标模型。这里的切法向耦合摩擦用手推导数快约 **6 倍**。二维转子碰摩的采样力使用 FFT 和批量反向传播，AD 完成 Newton 求解快约 **2.8 倍**，组装完整二阶方向导数仍以手推更快。

相对差为两套结果之差的 Frobenius 范数除以两者范数的较大值。高刚度下还要独立核验接触窗与绝对误差。计时使用 PyTorch CPU、float64、两轮预热、交替顺序和 11 次重复。[完整精度与计时图](demo/results/reference/derivatives/comparison.png) · [逐次记录](demo/results/reference/derivatives/timings.csv) · [差分步长与高精度积分复核](docs/derivatives.md)

## Petrov 论文复算与核心功能

![五档激振幅值下的基频与二次谐波频响、受迫共振峰轨迹和反向滑移尖峰](docs/figures/response_atlas.png)

**读图**　纵轴采用对数刻度。实线是五档激振幅值的扫频结果，虚线连接随激励变化的共振峰。右图橙色菱形处，二次谐波在 **3.449725 rad/s** 达到尖峰。此时粘着区里刚出现一段反向滑移，导数从正跳到负。图中 $a=180$ 与 $181$ 之间的虚线断开，因为加密后仍无法确认两峰连续。[图 4 模型与数据](papers/2006_direct_resonance/README.md) · [尖峰诊断](docs/methods/06_nonsmooth_resonance.ipynb) · [重绘此图](docs/figures/response_atlas.py)

| 研究问题 | 求解入口 | 可复核的结果 |
|---|---|---|
| 大刚度下为什么残差很小，接触力却算错？ | `Gap`、`Friction`、`FrequencySweep` | [刚度 $10^8$ 的间隙](docs/methods/01_gap_integration.ipynb)中，1024 点漏掉整段接触，事件法给出平均力 0.295282 |
| 接触解残差很小，为什么仍会漏解？ | `AdaptiveContact`、`turn_sections`、`ContactHarmonics.recover` | [三个进阶实验](docs/contact_survey.md)分别展示 H5 漏掉七倍频共振、两根随升阶消失、时域积分跨过短接触 |
| 短到一个周期万分之一的碰撞，能否检出？ | 解析区间卷积、Newton–GMRES、驻点余量 | [实验 13](docs/methods/13_contact_krylov.ipynb)从 H223 的四次接触追到 H1055 的五次接触，附[时域核验与计时](docs/contact_krylov.md) |
| 固定刚度求导奇异，折返值还能求导吗？ | 一个增广伴随方程复用三列接触导数 | [实验 14](docs/methods/14_turn_sensitivity.ipynb)用六次邻点求峰与时域解复核，附[精度和计时](docs/contact_family.md) |
| 三条同频解中有一条失稳，接下来会发生什么？ | 弧长、返回矩阵、两周期谐波平衡 | [实验 15](docs/methods/15_contact_family.ipynb)定位乘子穿过 −1，在十个刚度点确认稳定的两周期解 |
| 两周期解快要并回单周期解，怎样追下去？ | 给定奇次幅值，释放刚度，再回到原刚度复核 | [实验 16](docs/methods/16_contact_amplitude.ipynb)比较两种预测，解释[高阶截断怎样改变局部解数和弱信号误差](docs/contact_limits.md) |
| 平衡残差很小，交替运动就算准了吗？ | 检查奇次尺度、跨阶跨度和独立的两周期返回 | [实验 17](docs/methods/17_contact_adaptive.ipynb)分离交替量。[对照实验](docs/contact_adaptive.md)展示跳阶恢复、错误停阶和幅值截面的两种线性解法 |
| 振幅相同，接触面状态也相同吗？ | 分区守恒、全粘反证和逐谐波有限元回代 | [实验 18](docs/methods/18_shroud_stick.ipynb)检查微滑漏判。[八叶盘算例](docs/shroud_patches.md)中平均接头全程闭合，256 对节点中有 96 对在周期内分离 |
| 频响上多出的峰是真的吗？ | 相位锁定、双切向解析切线和全阶伴随 | [实验 19](docs/methods/19_sampling_phase.ipynb)比较同一方程的三个、两个和一个峰。[分布叶冠](docs/shroud_peaks.md)逐阶核对峰频与预载灵敏度 |
| 旧峰频的响应降低，实际峰值会升高吗？ | 逐点预载梯度与峰值包络曲率 | [实验 20](docs/methods/20_pressure_peak.ipynb)给出两片接头的解析解。[八叶盘寻优](docs/shroud_pressure.md)再看预载向外缘转移的收益与限度 |
| 粘滑与分离怎样改变响应？ | [事件积分](nhp/forces/events.py)、伪弧长延拓 | [接触论文图 2–8](papers/2003_friction_interface/README.md)共 44 条轨迹、16,307 个点，按列明的相位与预载假设，37 个选定读数落在估读容差内 |
| 改变刚度、间隙或预载时峰值如何变化？ | `ParameterSweep`、`ParameterGrid`、`PeakTrack` | [恒预载摩擦寻优](docs/methods/04_resonance.ipynb)得到该模型基频峰的局部最优预载约 410.17 |
| 导数不连续时怎样追峰？ | `PeakSearch` 双侧复解、局部重扫、参数二分 | [周期分离](papers/2006_direct_resonance/results/fig4_tracking.csv)的 637 个工况中，574 个光滑峰、41 个尖峰候选，22 个窗内未确认 |
| 设计参数变化会怎样影响响应？ | `Sensitivity`、隐式一阶与二阶导数 | [扰动重算](docs/methods/02_sensitivity.ipynb)与[共振峰灵敏度](papers/2009_peak_sensitivity/README.md) |
| 同一频率下的多条响应支都稳定吗？ | `Stability`、Hill 谱 | [Duffing 同频三解](docs/methods/03_stability.ipynb)的中间支失稳，另用时域变分独立核验 |
| 主支之外还有孤立解吗？ | `CubicSearch`、`Sweep.crossings`、`FrequencySweep.solve_loop` | [四质量立方弹簧](docs/cubic_isola.md)在 70 Hz 的三条轨道与独立多起点核验 |
| 能否接入已有结构矩阵？ | [nhp.fem](nhp/fem/) | [ANSYS 与 Abaqus 矩阵导入](docs/fem.md)、自由度映射、降阶及教学矩阵对照 |

**适用范围**　当前重点是多自由度和降阶系统。`PeakTrack` 处理光滑驻点。`PeakSearch.solve` 用频率作局部坐标，`solve_arc` 用三个相邻弧长点校正指定谐波峰。事件合并或擦边时，经典导数可能不存在。带滑块历史的摩擦需要额外的状态变分，通用 Hill 接口会拒绝这类问题。算例 04 的[专用变分算法](nhp/analysis/contact_stability.py)要求对角结构矩阵、单向耦合且每周期发生滑移或分离。

## 从有限元到叶盘摩擦响应

[有限元接口](docs/fem.md)支持 ANSYS 和 Abaqus 矩阵，也可在同一四面体网格上选择 scikit-fem 或 Warp。[18 叶整盘实算](docs/rotor_fem.md)从 60,912 个自由度降至 90 维，保留 36 个物理坐标。140 Hz 下，无接头线性测点的相对误差从基础降阶的 4.61% 降至 3.16e-6。摩擦连接采用教学参数，真实叶冠的预载和接触几何仍待[独立验证](docs/fem_plan.md)。

[定频谐波实验](docs/harmonic.md)用一个立方振子解释时域配点、采样混叠和自适应增阶，随后对间隙接触使用事件积分。

## 与相关工作的联系

| 参考工作 | 对应做法 | 在 `nhp` 中如何使用或扩展 |
|---|---|---|
| [Petrov 与 Ewins，2003](https://doi.org/10.1115/1.1539868) | 按接触状态解析投影力及其导数 | 保留解析公式，同时让 PyTorch 对包含可微端点和粘着历史的投影求导 |
| [Petrov，2006](https://doi.org/10.1115/GT2006-90147) | 联立平衡与指定谐波驻值方程 | 增加波形峰、双侧尖峰检查与分段追踪，显式保留未确认的工况 |
| [Petrov，2017](https://doi.org/10.1115/GT2017-64023) | 沿周期响应支求稳定指数的参数导数 | 对比频域周期切线与含滑块记忆的单周期矩阵，显式传播事件时长导数 |
| [Petrov，2018](https://doi.org/10.1115/GT2018-76545) | 联立周期响应和给定增长率条件 | 在独立法向块上用分段解析流追踪中性边界和非零增长率曲线 |
| [NLvib · Jenkins 元件](https://github.com/maltekrack/NLvib/blob/c7e90068784cf498a45542521a9a1489fd659420/SRC/HB_residual.m#L251-L292) | 在相位网格上递推滑块和切线，再做 FFT | 同一力元可切换采样或事件积分，便于定位窄接触窗误差 |
| [tmdsimpy · 二维干摩擦](https://github.com/tmd-lab/tmdsimpy/blob/28a3ec711fda5e244441848a33663d74d6e7ed66/tmdsimpy/jax/nlforces/elastic_dry_fric_2d.py#L723-L798) | 在采样网格上更新摩擦历史，用 JAX `jacfwd` 求导 | 用 PyTorch 实现事件投影的自动微分，与同点手推切线及二阶方向导数核对 |
| [hb-ad · 航空发动机算例](https://github.com/shuizidesu/hb-ad/blob/62e3fa1ff3982b414b80edca6315b1541ae5aa79/example_aero_engine.py#L127-L184) | 对时域残差做 `rfft`，用 PyTorch `jacrev` 求 Jacobian | 线性动刚度按阶组装，自动微分集中在非线性力投影，平衡支灵敏度通过隐式方程求解 |

对比限定在链接所指的论文与源码版本。上面的速度数据只比较 `nhp` 内部两套实现。[更多源码对照](docs/implementations.md) · [Petrov 方法与公式索引](docs/petrov.md)

## 深入阅读与复现

- **学习算法**　[理论](docs/theory.md) · [求解过程](docs/algorithms.md) · [12 本带输出的 Notebook](docs/methods/README.md) · [架构与扩展](docs/architecture.md)
- **选择问题**　[14 个教学算例](demo/basics/README.md) · [运行与导出](docs/examples.md) · [31 条文献记录](papers/README.md)，其中 10 项部分复算原模型、7 项验证方法、14 项列出缺失输入。30 篇 Petrov 文献均有[八叶盘替代算例](docs/disk_contact.md)，另有[百万等效自由度的峰值与三解核验](docs/disk_refinement.md)。
- **离线阅读**　克隆后用浏览器打开 `docs/guide.html` 和 `papers/index.html`。图、表和公式随仓库提供。论文原文按 DOI 访问。

```bash
python -m unittest discover -s tests
python -m demo.compare_derivatives --repeat 11 --no-show
python -m papers.2006_direct_resonance.separation
python -m papers.2006_direct_resonance.overlay
python docs/figures/response_atlas.py
```

后面三条命令重新求解主页图中的峰轨迹、叠加已有扫频数据并绘图。若要从头重算 2006 年论文的全部低维算例，运行 `python -m papers.2006_direct_resonance.run`。
