# nhp 的求解流程与扩展边界

[首页](../README.md) · [完整算例](../demo/workflow.py) · [算法](algorithms.md) · [Petrov 论文导读](petrov.md) · [开源实现](implementations.md)

## 从哪里开始

| 目录 | 适合放什么 | 入口 |
|---|---|---|
| `nhp` | 共享方程、力元、求解器和矩阵操作 | [Petrov 接触模型](../nhp/models/petrov.py)、[分段打靶](../nhp/shooting.py)、[周期约束](../nhp/fem/cyclic.py)、[双切向摩擦](../nhp/forces/jenkins.py) |
| `demo` | 可逐格修改参数、检查平衡残差的教学算例 | [入门和进阶](../demo/README.md) |
| `papers` | 按论文整理输入、图号和复算范围 | [文献索引](../papers/README.md)、[叶冠有限元替代模型](disk_contact.md) |
| `research` | 按问题选择工况、参考解和验证指标 | [装配、降阶和摩擦耗时](../research/benchmarks/README.md) |
| `docs/methods` | 用 Notebook 解释公式、近似条件、求解步骤和误差 | [数值实验](methods/README.md) |

临时问题放在 [research](../research/README.md)。验证充分后，完整的物理算例进入 [demo](../demo/README.md)，单项算法对照进入 [docs/methods](methods/README.md)。按原文图号复算时使用 `papers/<年份_关键词>/run.py`。独立的叶冠模型由每篇的 `fem.py` 求解，`comparison.csv` 记录原文图号、可比量和限制。两套结果分别放在 `results/` 与 `results/fem/`。

以叶冠为例，网格的材料、配对和面积权重定义在 [ndcsi4.py](../nhp/models/ndcsi4.py)。通用单元装配放在 [fem](../nhp/fem/)，不依赖特定论文。论文算例定义激励、预载、观测量和验证频点。研究计时直接调用同一个[接头模型](../papers/disk.py)，更换装配后端时分别缓存矩阵和模态。原始网格可以共用，每个实验在自己的 `results/` 中输出。

## 每次修改怎么检查

发布包仅包含 `nhp`。Ruff 的 `TID251` 规则检查核心包是否反向导入 `demo`、`papers`、`research`、`docs` 或 `tests`。若多个算例共享一段求解逻辑，先将它提炼成只依赖模型与配置的函数，再从各个算例调用。

~~~bash
python -m pip install ruff==0.12.0
ruff check
ruff format --check
python -m unittest discover -s tests -v
python -m docs.build_pages
~~~

[GitHub Actions](../.github/workflows/quality.yml) 在主分支推送和拉取请求上检查格式、独立安装导入、CPU 回归及离线网页构建。每次校验日志格式，仅改日志的收尾提交再用完整历史检查提交覆盖。CI 不上传结果或下载第三方网格。缺少 GPU、网格或预生成图册的测试会显示为跳过。变更 CUDA 或外部模型时，应在有相应设备和输入的工作区复测并在[更新日志](../CHANGELOG.md)记录验证范围。

## 从谐波平衡方程选择算法

`HarmonicBalance` 统一给出 $R(q,\omega,p)$、切线和参数偏导。局部求解回答“从这个初值出发能得到哪个根”，多解发现负责寻找别的初值。分支延拓追踪相连的解，响应分析计算它们的峰值、导数和稳定性。

```text
Harmonic Balance                          nhp/harmonic/
├── Local Solver       局部求解            nhp/local/
│   ├── Newton                            newton.py
│   └── Levenberg-Marquardt               lm.py
├── Solution Discovery 多解发现            nhp/discovery/
│   ├── Polynomial Search                 polynomial.py
│   ├── Multi-start Search                multistart.py
│   └── Deflation / Homotopy              deflation.py, homotopy.py
├── Continuation       分支延拓            nhp/continuation/
│   ├── Frequency                         frequency.py
│   ├── Parameter                         parameter.py
│   ├── Isola                             isola.py
│   └── Fold                              fold.py
└── Analysis           响应分析            nhp/analysis/
    ├── Resonance Peak                    resonance.py, peak_search.py
    ├── Sensitivity                       sensitivity.py
    └── Stability                         stability.py, contact_stability.py
```

[弧长步进](../nhp/continuation/arclength.py)与[分支记录](../nhp/continuation/branch.py)由频率和参数延拓共用。[分支后处理](../nhp/analysis/response.py)按已接受点恢复对应参数。支上的两个点即使频率和幅值相同，也要比较包含相位和直流项的完整状态。

| 已有信息 | 下一步 | 验证 |
| --- | --- | --- |
| 只有模型和一个初值 | 用 [Newton](../nhp/local/newton.py) 或 [LM](../nhp/local/lm.py) 校正 | 检查原问题的残差，LM 可能停在非零极小值 |
| 只有一条扫频曲线 | [单立方弹簧凝聚](../nhp/discovery/polynomial.py)或[多起点](../nhp/discovery/multistart.py)，再与 `curve.crossings` 比较 | 单个遗漏解只是新起点，须通过[同向闭合判定](../nhp/continuation/isola.py)才能确认闭环 |
| 多次回到同一根，或直接启动失败 | [消去已知根](../nhp/discovery/deflation.py)或从易解工况做[实参数同伦](../nhp/discovery/homotopy.py) | 消去后重新检查原残差。同伦途中可能换支，在折返处改用伪弧长 |
| 频率或幅值沿弧长反转 | 分别校正[频率折点](../nhp/continuation/fold.py)与[幅值峰](../nhp/analysis/peak_search.py) | 用 Floquet 增长率另行判定稳定性 |

[Petrov 扩展实验](../research/README.md)使用同一套接口，专门检验大刚度初值、摩擦分离的解支覆盖、降阶的峰频偏差。

## 在谐波包中选择离散方法

[nhp.harmonic](../nhp/harmonic/) 将物理矩阵、线性算子、Fourier 变换与残差分开。组装层和分析层之间仍使用原有的实系数顺序。

| 任务 | 入口 | 检查 |
| --- | --- | --- |
| 一般频响、事件积分、峰值和灵敏度 | [HarmonicBalance](../nhp/harmonic/balance.py) | 单独检查谐波阶次和采样数。二阶收缩在 [derivatives](../nhp/harmonic/derivatives.py) 中 |
| 在一个频点判断截断是否足够 | [AdaptiveHB](../nhp/harmonic/adaptive.py) | 逐级补零并校正，检查返回值的 `converged` 和 `history` |
| 摩擦分离时升阶，检查短滑移 | [AdaptiveContact](../nhp/analysis/contact_order.py) | 单个二维端口，逐段比较事件、时长和响应，见[选阶方法](harmonic.md) |
| 用相位位移求定频周期解 | [TimeCollocation](../nhp/harmonic/collocation.py) | 只支持常矩阵、定幅谐波载荷和无记忆采样力。用 `to_fourier` 后比较 |

两种离散方法共用 [Fourier 变换](../nhp/harmonic/fourier.py) 和定频 Newton 求解器。[数值实验](harmonic.md)展示了为什么相同采样网格上的解一致仍可能受混叠影响。

## 从物理方程到可选分析

物理模型描述 $M\ddot x+C\dot x+Kx+f_n=f_l$。同一套结构可以用不同的谐波阶数、采样网格和导数实现。`Model` 不保存截断阶数、力元或求解器。`Model`、`DynamicStiffness`、`HarmonicBalance` 放在[谐波包](../nhp/harmonic/)，分别表示物理量、线性 Fourier 算子和平衡方程。

```text
Model(K,C,M)       fl(ω)       fn       HBConfig(H,Nt,derivatives)
     └───────────────┴──────────┴───────────────┘
                     HarmonicBalance
                         R, J, Rω, Rp
          ┌───────────────┼──────────────────┐
    FrequencySweep   ParameterSweep       PeakTrack / PeakSearch
      (q,ω)             (q,p)            (q,ω,p)     (q,ω) at p
          └─────── Sweep ──┘               PeakPoint[] / PeakStep
                     ↓
          Stability / Sensitivity
```

先求一条频响便于选初值和检查多解。已有可信峰点时，追峰也能直接启动。参数组合位于外层，每个组合重新绑定力律和投影缓存。无需为每一种分析重新组装物理矩阵。

| 用户给出 | 代码入口 | 输出及使用约定 |
| --- | --- | --- |
| 同形实矩阵，或三个单自由度标量 | [Model](../nhp/harmonic/model.py) | `K,C,M` 均为 float64。`natural_frequencies()` 在对称、正定质量假设下返回 Hz |
| 直流与基频激励，或同步不平衡激励 | [loads](../nhp/loads.py) | `fl.bind` 按自由度和阶数生成新对象，支持 $F_l,F_{l,\omega},F_{l,\omega\omega}$ |
| 非线性力、局部自由度、积分方式 | [forces](../nhp/forces/) | `Gap`、`Friction` 可选事件积分，`DoubleGap`、`Cubic`、`CoupledCubic`、`Rub` 使用采样 |
| 截断、样本和微分 | [HBConfig](../nhp/harmonic/balance.py) | `harmonics=H` 表示最高正阶，内部 `Nh=H+1` 含直流。最低要求 $N_t>2H$，仍需收敛检查 |
| 频带、步长或试探频率 | [FrequencySweep](../nhp/continuation/frequency.py) | `solve` 收集结果，`steps` 逐点返回 $(\omega,q,\mathrm{info})$。`failure` 标记提前终止 |
| 固定频率或独立工况 | [ParameterSweep 和 ParameterGrid](../nhp/continuation/parameter.py) | 前者延拓单个力参数，后者按笛卡尔积逐工况运行。二者都保留基准工况 |
| 峰频初值、参数范围、自由度和谐波 | [PeakTrack](../nhp/analysis/resonance.py) | 校正局部驻点，正向或反向延拓至指定参数，逐点核对负曲率 |
| 频窗、峰值定义、独立建模函数和参数序列 | [PeakSearch](../nhp/analysis/peak_search.py) | `sample` 定频求解与求导，`solve` 双侧复核，`solve_arc` 在折点附近用局部割线投影校正，`trace` 返回各工况的峰与分段编号 |
| 已接受的频响或参数支，选做点号 | [Stability 和 Sensitivity](../nhp/analysis/response.py) | 返回增长率与三态判据，或 $q_p,q_{pr}$。给定参数支会逐点恢复参数值 |

`FrequencySweep` 未给步长时，用频带的 1% 估计初始弦长。只传 `probe` 或 `arc_len` 中的一种。默认按旧算例保留弧长步，允许最后一步跨过边界。`endpoints=True` 把初始点和校正后的精确终点也纳入结果。频率折返时不能排序或按频率去重。`indices` 指沿支的步号。

## 为什么这样拆分

**残差是各任务的共同入口。** 第 $h$ 阶实动力刚度与总残差为

$$
A_h=\begin{bmatrix}D_h&G_h\\-G_h&D_h\end{bmatrix},
\quad D_h=K-(h\omega)^2 M,\quad G_h=h\omega C,
\qquad R=Aq+F_n-F_l.
$$

[Newton](../nhp/local/newton.py) 和[弧长求解器](../nhp/continuation/arclength.py) 共享残差与校正逻辑。定频解 $R=0$，扫频在 $(q,\omega)$ 上再加一道弧长约束。共振峰额外要求 $g=(Pq)^T(Pq_\omega)=0$，其中 $Jq_\omega=-R_\omega$，$P$ 选择目标谐波。驻值还需判别极大、极小。精确折点的 $J$ 可能奇异，不能把常规定频灵敏度公式直接套到折点上。[Petrov 的寻峰工作](https://doi.org/10.1115/GT2006-90147) 与 [BifurcationKit 等实现](implementations.md) 分别解释了附加方程和延拓的作用。

**尖峰与光滑驻点分开处理。** `PeakTrack` 沿光滑指定谐波驻点做伪弧长延拓。`PeakSearch` 在各参数值上用定频 Newton 与一阶灵敏度括住导数反号处，同时检验峰高和两侧系数。模型由 `factory(p)` 构造，可直接改变激振幅值。连续工况应使用相同的 Fourier 系数布局。`trace` 在丢峰时尝试弧长重扫，在大频差处补算参数中点。这两种操作都不能保证找到全部共存解。见[实验 06](methods/06_nonsmooth_resonance.ipynb)。

**先保证投影正确，再讨论收敛。** [Petrov 与 Ewins 的接触元件](https://doi.org/10.1115/1.1539868) 在状态区间上计算力与切线。现有程序把开闭、粘滑的事件定位放进 [events](../nhp/forces/events.py)，再由 [自动微分](../nhp/forces/auto/) 或 [解析微分](../nhp/forces/analytic/) 处理区间及端点。$k=10^8$ 的算例中有一段接触窗只有 0.001263 rad，等距采样可能整段漏掉。此时即使采样方程残差趋于零，接触力仍会出错。擦边、接触状态重排和严重病态还需单独检查。事件积分、行列缩放和缩步解决的是不同问题。见[积分实验](methods/01_gap_integration.ipynb)。

**区分重复求值与相邻解。** 对内置 `Friction(integration="event")` 的解析投影，残差和切线常在同一点求值。仅当局部谐波系数、接触参数和规定载荷相位逐项相等时，才复用上一次的力和切线。每次重新装配全局自由度。计时钩子分别记录 `aft.project_force` 和 `aft.reuse_force`，读取 `x_time` 或 `f_time` 才重建该次采样时程。AD 仍按当前计算图求导。若法向试力直流量的绝对值严格超过各次谐波幅值之和与舍入余量，可直接判定整周期贴合或分离。擦边仍逐根定位。见[原位更新与擦边测试](../tests/test_event_reuse.py)。

**检查外激励对频率的依赖。** 当前力元没有显式时间速度项，因此 $R_\omega=A_\omega q-F_{l,\omega}$，$R_{\omega\omega}=A_{\omega\omega}q-F_{l,\omega\omega}$。对 `UnbalanceLoad`，两项中分别要减 $2\omega U$ 和 $2U$。本次已统一[响应灵敏度](../nhp/analysis/sensitivity.py)与 [Hill 特征值灵敏度](../nhp/analysis/stability.py)的频变外载处理，见[独立测试](../tests/test_analysis.py)。若将来引入速度力，还需传入 $\dot x=\omega x_\theta$ 并加入显式 $F_{n,\omega}$。

**区分一维路径与多参数集合。** `ParameterGrid` 可以遍历多个参数的组合，各次从自己的起点出发。`ParameterSweep` 与 `PeakTrack` 沿一条连续解支跟踪。若两个参数都未知，必须再给关系，例如固定峰幅或某一失稳边界条件，才能确定一维路径。两种扫描均不能保证找齐孤立解支。

**失稳和几何折返分别检验。** [Hill 法](https://doi.org/10.1115/1.4034353) 在扰动方程中用 $d/dt+\lambda$ 替换时间导数。`Stability` 按 $\max\operatorname{Re}\lambda$ 与容差比较，临界附近应增加截断阶数并用时域变分核验。[稳定性实验](methods/03_stability.ipynb) 展示同频三解。Jenkins 摩擦有滑块历史，当前拒绝用无内状态的 Hill 矩阵给出稳定标签。

## 摩擦与接触扩展

[两自由度接触稳定性](../nhp/analysis/contact_stability.py)从事件积分的分段结果重建粘滑、分离时长和导数。`contact_modes(problem, omega, q)` 接受扫频点，返回切向和法向的 Floquet 指数及参数导数、响应导数和状态序列。只适用于对角结构矩阵、单向法切耦合、每周期有记忆重置的 Jenkins 元件。与[通用 Hill 接口](../nhp/analysis/stability.py)分开，详见[三支验证](../demo/03_contact_stability.ipynb)和[叶盘扩展计划](fem_plan.md)。

[固定频率的漂移接触](../nhp/forces/drift.py) 在 $x(\theta)+v\theta/\omega$ 上按速度转向和饱和事件投影，返回恒法载下的力和固定漂移切线。用于 [2019 高能碰摩](../papers/2019_high_energy_rubbing/README.md)。若继续延拓频率，还要计入漂移随频率的导数。

[时域微凸体](../nhp/forces/transient.py) 用隐式步进计算给定一维或平面轨迹的剪力，支持标量时变刚度和方向相关摩擦系数。用于 [2003 时域算例](../papers/2003_time_domain_friction/README.md)。两者都没有注册成自动微分或稳定性通用力元。通用周期粘滑问题仍使用 `Friction`。

## 包结构与数据流

安装包 `nhp` 包含四组算法以及模型、载荷、力元与辅助工具。`demo/`、`papers/` 和 `research/` 是同级的调用端，只在仓库中运行。核心方程不反向导入算例、图形库或报告生成器。安装 `pip install -e ".[demo,notebooks]"` 可同时使用绘图和笔记本工具。

| 位置 | 职责 | 边界 |
| --- | --- | --- |
| [nhp](../nhp/) 和 [nhp.forces](../nhp/forces/) | 物理矩阵、外载、力投影、平衡方程、延拓和后处理 | 不指定某篇论文的载荷、初值和测点 |
| [nhp.fem](../nhp/fem/) | [ANSYS、Abaqus 读入与 T4 装配](fem.md)，用 Craig–Bampton 保留物理坐标，再投影成 `Model` | 构造的教学输入在 [nhp/models/fem](../nhp/models/fem/)，不含商业软件求解器 |
| [nhp.models](../nhp/models/) | 复用叶片、转子、三自由度结构与追峰工况 | 具体拓扑、坐标变换和量纲留在建模层 |
| [nhp.tools](../nhp/tools/) | 参数解析、计时、结果保存、绘图与批量对照 | 图形和文件写入在求解循环之外 |
| [demo](../demo/) | 演示如何组合库接口 | 默认存入 `demo/results/<脚本名>/<ad或analytic>/`，可选积分的入口再按 `event`、`aft` 区分 |
| [papers](../papers/) | 逐篇核对原文、重建方程并对照指定图表 | 每个研究主题用年份和关键词命名，结果与本篇输入相邻 |
| [research](../research/README.md) | 在已有模型上实验新方法，比较独立数值证据 | 按问题命名，保存脚本与说明，本机输出写入每个主题的 `results/` |

例如 [2003 接触与摩擦](../papers/2003_friction_interface/) 把法向载荷相位和预载补偿保留为工况选项。`README.md` 写明方程、原始读数与假设，`run.py` 通过 `nhp` 求解，`results/` 存放曲线和对照表，`notebook.ipynb` 串联公式、代码和图。仅有文献资料、尚缺必要输入的目录记录缺项，不提供虚拟脚本或伪造的计算结果。

## 扩展模型和力元

- [叶片](../nhp/models/blade.py) 自己组装环形拓扑、行波激励和接触变换。`prepare_analytic` 提供局部力、切线和方向导数，`uses_fft_samples` 请求已重构的位移。核心无需注册叶片类型。[转子](../nhp/models/rotor.py) 通过 `harmonics(Nh)` 提供随转速变化的线性算子。[算例追峰策略](../nhp/models/peaks.py) 单独保存全粘阈值和特定尺度。
- 新力元可继承 [Force](../nhp/forces/base.py)，声明 `DOF`、可变标量 `parameters` 和 `get_f(x, dx, d2x)`。这里 `dx,d2x` 是相位导数。事件力可提供 `project_fourier`。先通过自动微分与中心差分核验，再接解析实现。自定义可变内部状态需自行保证各工况独立。`with_parameters` 浅复制力律，内置力的历史按周期重建。同一实例的投影缓存不可并发写。
- `Sweep.harmonic_amplitude(dof,harmonic)` 对全局自由度取 $\sqrt{a_h^2+b_h^2}$。`Sweep.amplitude` 按力元局部坐标计算采样波形的绝对峰值。两者在含直流偏移或高次谐波时通常不同。

## 下一步扩展及验收依据

| 顺序 | 建议 | 最小验收 |
| --- | --- | --- |
| 1 | 让多个力元分别给出 $u_i=B_i x$，再用 $B_i^T f_i$ 回装。对降阶基 $V$ 使用 $B_iV$。参考 [tmdsimpy 和 NLvib](implementations.md) | 两节点作用反作用、虚功、切线与已知叶片结果一致。当前一个问题绑定一个力对象 |
| 2 | 保留 [ANSYS/Abaqus 读入](fem.md)，扩展稀疏、模态或界面动态柔度算子，避免全局稠密 Fourier 矩阵 | 小模型与直接法逐点比较，检查凝聚频率导数与极点附近的条件数。当前单块内存约 $8[2(H+1)n]^2$ 字节 |
| 3 | 以周期闭合的滑块状态构造单周期变分，传播分离和重接触事件 | 先与光滑系统 Hill 谱核对，再检查粘滑扰动与直接积分。全粘静态多解需声明初始历史 |
| 4 | 加入物理矩阵、激励参数的导数与边界延拓 | 用独立扰动核对 $R_p=A_pq+F_{n,p}-F_{l,p}$，再分别验证峰、折点、倍周期及复乘子过单位圆 |

## 旧脚本迁移

公开的 `from nhp import ...` 入口继续可用。以前直接引用内部文件的外部脚本请按下表更新。库内代码、算例和 Notebook 已采用新的路径。

| 旧入口 | 新入口 |
| --- | --- |
| `nhp.solver` | `nhp.local` 提供 Newton、LM 和诊断，`nhp.continuation` 提供 `ArcLengthSolver` |
| `nhp.cubic_search` | `nhp.discovery` |
| `nhp.sweep` | `nhp.continuation` |
| `nhp.resonance` 与 `nhp.peak_search` | `nhp.analysis.resonance` 与 `nhp.analysis.peak_search` |
| `nhp.sensitivity`、`nhp.stability`、`nhp.contact_stability` | 分别移到 `nhp.analysis` 下的同名模块 |
| `src.Model.Model(M,C,K,Nh)` | `Model(K=K,C=C,M=M)` 和 `HBConfig(harmonics=Nh-1)` |
| `HarmonicLoad(dofs,Nh,Nf,...)` | `HarmonicLoad(dofs,...)`，由平衡层绑定大小 |
| `make_problem(...)`、`Newton_Solver(**problem)` | `HarmonicBalance(model,fl,fn,config)`、`NewtonSolver(problem)` |
| `problem["model"].get_A(w)`、`problem["aft_method"]` | `problem.linear.get_A(w)`、`problem.aft` |
| `frequency_sweep(problem,...)` | `FrequencySweep(...).solve(problem)`，流式使用 `.steps(problem)` |
| `src.ForceNonlinear.Gap_Double` | `nhp.forces.DoubleGap` |
| `models.*`、`fem.*`、`tools.*` | `nhp.models.*`、`nhp.fem.*`、`nhp.tools.*` |
| `results/` | `demo/results/` 保存本机输出，随仓库提供的数值基准放在 `reference/` |
| `src.FEM.FEMatrices`、`fe.to_model(Nh)` | `nhp.fem.matrices.FEMatrices`、`fe.to_model()`，组装时另给 `HBConfig` |
