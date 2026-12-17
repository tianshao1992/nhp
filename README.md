<p align="center">
  <a href="docs/logo.md"><img src="docs/figures/nhp-resonance.png" width="288" alt="nhp"></a>
</p>

# nhp · 非线性振动的谐波平衡求解器

**Nonlinear Harmonic Balance in PyTorch**　[English](README.en.md) · [算例解析](docs/showcase.md) · [图解入门](docs/README.md) · [七个数值实验](docs/notebooks/README.md) · [Petrov 论文复算](examples/README.md)

**同一个转速，转子可以有几种响应？求到的共振峰稳定吗？** `nhp` 用 PyTorch 求解多自由度系统的非线性周期振动。从 $M,C,K$、外载和非线性力出发，沿折返分支扫频，追踪受迫共振峰，计算灵敏度与稳定性。

开发新力律时，**自动微分**让你直接对力的投影求导。批量扫参时，可切换到**手推解析微分**，复用同一套求解器。两条路径都能处理 Petrov 式的分段接触积分。[看七组精度与速度对照](docs/derivatives.md) · [三个算例的方程与验证](docs/showcase.md)

## 01　二维转子碰摩，峰值降低时轨道反而失稳

![改变不平衡量与摩擦系数时的转子频响、受迫峰线和稳定性转变](demo/results/reference/rub_peaks/figure.png)

深色虚线连接不同参数下的**受迫响应峰**。实心圆表示峰上轨道稳定，空心圆表示失稳。右图固定不平衡量 $U=80$ g·mm，将摩擦系数从 0.20 提高到 0.70，峰值半径由 **158.85 降至 121.02 μm**，但峰上轨道在 $\mu\approx0.375095$ 越过稳定边界。只看峰高会错过这个变化。

两套微分后端分别计算 9 条独立频响和 123 条峰记录。用同步圆轨道方程复核峰频，再用旋转坐标系变分方程复核 Hill 增长率。[代码](demo/rub_peaks.py) · [频响](demo/results/reference/rub_peaks/sweeps.csv) · [峰值和判稳](demo/results/reference/rub_peaks/peaks.csv)

## 02　三自由度、三个限位，刚度达到 $10^{12}$ N/m

![三自由度系统四次折返，96 rad/s 处五个交点，右侧三段限位接触均在相邻采样点之间](demo/results/reference/stiff_stops/figure.png)

沿同一条支从 40 扫到 130 rad/s，保留 **710 个点、四次折返**。在 96 rad/s 的截面上分别校正出五组解。右图放大第一质量块基频幅值最大的那组解。三段接触都落在相邻采样点之间，1,024 点等距采样给出的三个平均力全部为零，事件积分得到 **3.395、2.324、0.597 N**。

这里保持波形不变，只切换积分方式。再从较低刚度沿另一条路径复算这五组解。从五阶增至九阶后，最大解的第一质量块基频幅值降低约 5.1%。积分精度和谐波截断误差需要分开判断。[代码](demo/stiff_stops.py) · [频响](demo/results/reference/stiff_stops/sweeps.csv) · [三档刚度与两种截断复核](demo/results/reference/stiff_stops/checks.csv)

## 03　沿折返支追踪灵敏度和稳定边界

![耦合立方振子的多值频响、刚度灵敏度及两条中性稳定折点轨迹](demo/results/reference/branch_stability/figure.png)

三档激励下，实线稳定、虚线失稳。中图给出固定频率下相对位移基频幅值对立方刚度的灵敏度。靠近折点时，微小的刚度变化就可能显著改变响应。右图沿激励幅值追踪两条折点线，标出这条支上的三解区。

在 $F=0.175$、$\omega=2.22$ rad/s 处，三个周期解的最大增长率分别为 **−0.04260、+0.09274、−0.04020**。中间支失稳。时域变分与 Hill 计算的增长率最大绝对差为 $2.34\times10^{-8}$。[代码](demo/branch_stability.py) · [975 个灵敏度](demo/results/reference/branch_stability/branches.csv) · [62 个折点](demo/results/reference/branch_stability/folds.csv) · [同频三解复核](demo/results/reference/branch_stability/checks.csv)

## 运行三个算例

推荐 Python 3.11。在仓库根目录运行，结果写到 `demo/results/<算例名>/`。下面的 Python 片段只求一个碰摩峰，可以先用它对比两套微分后端。

```bash
git clone https://github.com/tianshao1992/nhp.git
cd nhp
python -m pip install -e ".[demo,notebooks]"
python -m demo.rub_peaks --no-show
python -m demo.stiff_stops --refine --no-show
python -m demo.branch_stability --no-show
```

```python
from demo.rub_peaks import SEARCH, rotor

for backend in ("analytic", "ad"):
    problem = rotor(unbalance=80, mu=0.70, derivatives=backend)
    peak = SEARCH.solve(problem, 200.0)
    print(backend, f"{peak.frequency:.6f} rad/s", f"{peak.amplitude*1e6:.3f} μm")
```

两个后端都给出 **200.088968 rad/s、121.022 μm**。初值 200 rad/s 用来选定局部峰。完整模型在 [`rotor`](demo/rub_peaks.py) 中组装。首次接触谐波平衡，可从[两自由度图解与最小代码](docs/README.md)开始。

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

**一个能手算的例子**　令 $x=a_0+\cos\theta$，$f=10[x-0.5]_+$。在 $a_0=0$ 处，两个事件后端都得到平均力的二阶导数 $F_0''=20/(\pi\sqrt{3})\approx3.675526$。改用固定 1024 点采样，两者都得到零。平均力仅相差约 $2.9\times10^{-6}$，但固定采样下参与接触的点数在局部不变，一阶导数形成了阶梯。

![接触区间移动，一阶导数的采样阶梯，以及事件积分和固定采样在曲率上的差异](docs/figures/event_derivatives.png)

[运行闭式对照实验](docs/notebooks/07_event_derivatives.ipynb) · [摩擦的自动微分实现](nhp/forces/auto/friction.py) · [摩擦的手推实现](nhp/forces/analytic/friction.py) · [事件根与计算图的推导](docs/derivatives.md)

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

**读图**　纵轴采用对数刻度。实线是五档激振幅值的扫频结果，虚线连接随激励变化的共振峰。右图橙色菱形处，二次谐波在 **3.449725 rad/s** 达到尖峰。此时粘着区里刚出现一段反向滑移，导数从正跳到负。图中 $a=180$ 与 $181$ 之间的虚线断开，因为加密后仍无法确认两峰连续。[图 4 模型与数据](examples/2006_direct_resonance/README.md) · [尖峰诊断](docs/notebooks/06_nonsmooth_resonance.ipynb) · [重绘此图](docs/figures/response_atlas.py)

| 研究问题 | 求解入口 | 可复核的结果 |
|---|---|---|
| 大刚度下为什么残差很小，接触力却算错？ | `Gap`、`Friction`、`FrequencySweep` | [刚度 $10^8$ 的间隙](docs/notebooks/01_gap_integration.ipynb)中，1024 点漏掉整段接触，事件法给出平均力 0.295282 |
| 粘滑与分离怎样改变响应？ | [事件积分](nhp/forces/events.py)、伪弧长延拓 | [接触论文图 2–8](examples/2003_friction_interface/README.md)共 44 条轨迹、16,307 个点，按列明的相位与预载假设，37 个选定读数落在估读容差内 |
| 改变刚度、间隙或预载时峰值如何变化？ | `ParameterSweep`、`ParameterGrid`、`PeakTrack` | [恒预载摩擦寻优](docs/notebooks/04_resonance.ipynb)得到该模型基频峰的局部最优预载约 410.17 |
| 导数不连续时怎样追峰？ | `PeakSearch` 双侧复解、局部重扫、参数二分 | [周期分离](examples/2006_direct_resonance/results/fig4_tracking.csv)的 637 个工况中，574 个光滑峰、41 个尖峰候选，22 个窗内未确认 |
| 设计参数变化会怎样影响响应？ | `Sensitivity`、隐式一阶与二阶导数 | [扰动重算](docs/notebooks/02_sensitivity.ipynb)与[共振峰灵敏度](examples/2009_peak_sensitivity/README.md) |
| 同一频率下的多条响应支都稳定吗？ | `Stability`、Hill 谱 | [Duffing 同频三解](docs/notebooks/03_stability.ipynb)的中间支失稳，另用时域变分独立核验 |
| 能否接入已有结构矩阵？ | [nhp.fem](nhp/fem/) | [ANSYS 与 Abaqus 矩阵导入](docs/fem.md)、自由度映射、降阶及教学矩阵对照 |

**适用范围**　当前重点是多自由度和降阶系统。`PeakTrack` 处理光滑驻点，`PeakSearch` 要求频率可作局部坐标。事件合并或擦边时，经典导数可能不存在。带滑块历史的摩擦需要额外的状态变分，当前 Hill 接口不对它给出稳定性判定。

## 下一步　叶片有限元

目前可读入 [ANSYS 和 Abaqus 导出的矩阵](docs/fem.md)，也有[集中参数叶片模型](demo/1_blade_lumped.py)。下一阶段将接入真实叶片的矩阵、接触面自由度映射和激励，先核对线性模态，再验证降阶后的接触响应与峰线。**当前三组结果均来自低维模型。**

## 与相关工作的联系

| 参考工作 | 对应做法 | 在 `nhp` 中如何使用或扩展 |
|---|---|---|
| [Petrov 与 Ewins，2003](https://doi.org/10.1115/1.1539868) | 按接触状态解析投影力及其导数 | 保留解析公式，同时让 PyTorch 对包含可微端点和粘着历史的投影求导 |
| [Petrov，2006](https://doi.org/10.1115/GT2006-90147) | 联立平衡与指定谐波驻值方程 | 增加波形峰、双侧尖峰检查与分段追踪，显式保留未确认的工况 |
| [NLvib · Jenkins 元件](https://github.com/maltekrack/NLvib/blob/c7e90068784cf498a45542521a9a1489fd659420/SRC/HB_residual.m#L251-L292) | 在相位网格上递推滑块和切线，再做 FFT | 同一力元可切换采样或事件积分，便于定位窄接触窗误差 |
| [tmdsimpy · 二维干摩擦](https://github.com/tmd-lab/tmdsimpy/blob/28a3ec711fda5e244441848a33663d74d6e7ed66/tmdsimpy/jax/nlforces/elastic_dry_fric_2d.py#L723-L798) | 在采样网格上更新摩擦历史，用 JAX `jacfwd` 求导 | 用 PyTorch 实现事件投影的自动微分，与同点手推切线及二阶方向导数核对 |
| [hb-ad · 航空发动机算例](https://github.com/shuizidesu/hb-ad/blob/62e3fa1ff3982b414b80edca6315b1541ae5aa79/example_aero_engine.py#L127-L184) | 对时域残差做 `rfft`，用 PyTorch `jacrev` 求 Jacobian | 线性动刚度按阶组装，自动微分集中在非线性力投影，平衡支灵敏度通过隐式方程求解 |

对比限定在链接所指的论文与源码版本。上面的速度数据只比较 `nhp` 内部两套实现。[更多源码对照](docs/implementations.md) · [Petrov 方法与公式索引](docs/petrov.md)

## 深入阅读与复现

- **学习算法**　[理论](docs/theory.md) · [求解过程](docs/algorithms.md) · [7 本带输出的 Notebook](docs/notebooks/README.md) · [架构与扩展](docs/architecture.md)
- **选择问题**　[15 个教学算例](docs/examples.md) · [30 条文献记录](examples/README.md)，其中 9 项部分复算原模型、7 项验证方法、14 项列出缺失输入。40 自由度转子需要另备原始矩阵。
- **离线阅读**　克隆后用浏览器打开 `docs/guide.html` 和 `examples/index.html`。图、表和公式随仓库提供。论文原文按 DOI 访问。

```bash
python -m unittest discover -s tests
python -m demo.compare_derivatives --repeat 11 --no-show
python -m examples.2006_direct_resonance.separation
python -m examples.2006_direct_resonance.overlay
python docs/figures/response_atlas.py
```

后面三条命令重新求解主页图中的峰轨迹、叠加已有扫频数据并绘图。若要从头重算 2006 年论文的全部低维算例，运行 `python -m examples.2006_direct_resonance.run`。
