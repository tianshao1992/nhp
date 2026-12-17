<p align="center">
  <a href="docs/logo.md"><img src="docs/figures/nhp-resonance.png" width="288" alt="nhp"></a>
</p>

# nhp · 非线性振动的谐波平衡求解器

**Nonlinear Harmonic Balance in PyTorch**　[English](README.en.md) · [图解入门](docs/README.md) · [七个数值实验](docs/notebooks/README.md) · [Petrov 论文复算](examples/README.md)

**接触只持续一个周期的万分之几，怎样算准它对共振峰的影响？** `nhp` 从质量、阻尼、刚度矩阵出发，求解多自由度系统的周期响应。它把 Petrov 的分段接触积分与 PyTorch 自动微分结合起来，保留一套手推解析导数，方便在同一个模型上核对精度、比较速度、追查收敛问题。

![五档激振幅值下的基频与二次谐波频响、受迫共振峰轨迹和反向滑移尖峰](docs/figures/response_atlas.png)

**读图**　纵轴采用对数刻度。实线是五档激振幅值的扫频结果，虚线连接随激励变化的共振峰。右图橙色菱形处，二次谐波在 **3.449725 rad/s** 达到尖峰。此时粘着区里刚出现一段反向滑移，导数从正跳到负。图中 $a=180$ 与 $181$ 之间的虚线断开，因为加密后仍无法确认两峰连续。[图 4 模型与数据](examples/2006_direct_resonance/README.md) · [尖峰诊断](docs/notebooks/06_nonsmooth_resonance.ipynb) · [重绘此图](docs/figures/response_atlas.py)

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

## 跑通第一条频响

建议使用 Python 3.11。下面的命令安装本项目、绘图和 Notebook 依赖，运行两自由度间隙模型，再复测上表。

```bash
git clone https://github.com/tianshao1992/nhp.git
cd nhp
python -m pip install -e ".[demo,notebooks]"
python -m demo.workflow --derivatives analytic --no-show
python -m demo.compare_derivatives --repeat 11 --no-show
```

![两自由度间隙系统，第一质量块受到简谐激励和单侧限位，第二质量块经弹簧耦合](docs/figures/gap_model.svg)

```python
from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model
from nhp.forces import Gap

model = Model(K=[[40, -4], [-4, 80]], C=[[0.4, 0], [0, 0.6]], M=[[1, 0], [0, 1]])
fl = HarmonicLoad((0,), sine=10)
fn = Gap((0,), g=1, k=2, integration="event")
config = HBConfig(harmonics=3, samples=256, derivatives="ad")
problem = HarmonicBalance(model, fl, fn, config)

curve = FrequencySweep(4, 8, arc_len=0.15, endpoints=True).solve(problem)
if curve.failure:
    raise RuntimeError(curve.failure)
omega, A1 = curve.values, curve.harmonic_amplitude(dof=0)
```

上面得到扫频点。以离散最大值为初值，再联立平衡方程与驻值条件校正峰频。

```python
from nhp import PeakTrack

i = A1.argmax()
track = PeakTrack("k", start=2, stop=4, frequency=omega[i], arc_len=0.5)
peaks = track.solve(problem, coefficients=curve.coefficients[i])
for p in (peaks[0], peaks[-1]):
    print(f"k={p.parameter:g}  ω*={float(p.frequency):.6f}  A₁={p.amplitude:.6f}")
```

![两自由度频响与局部共振峰放大图](demo/results/reference/workflow.png)

把限位弹簧刚度从 2 加到 4，基频峰从 **6.338814** 移到 **6.388557 rad/s**，幅值由 **3.883326** 降到 **3.850843**。[完整脚本](demo/workflow.py) · [两套后端的峰值表](demo/results/reference/README.md) · [物理量与代码逐项对照](docs/README.md)

## 核心功能与主要算例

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
python -m examples.2006_direct_resonance.separation
python -m examples.2006_direct_resonance.overlay
python docs/figures/response_atlas.py
```

后面三条命令重新求解主页图中的峰轨迹、叠加已有扫频数据并绘图。若要从头重算 2006 年论文的全部低维算例，运行 `python -m examples.2006_direct_resonance.run`。
