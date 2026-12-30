# nhp 更新日志 / Changelog

[项目首页](README.md) · [架构与接口](docs/architecture.md) · [教学算例](demo/README.md) · [论文复算](papers/README.md) · [研究实验](research/README.md)

更新按 Git 作者日期倒序排列，每组说明使用影响和复核方法。点击短哈希可查看对应差异。首批记录均使用 `0.2.0`，复现实验请同时保存提交号和求解配置。

<details>
<summary>旧脚本升级指南 · 求解器分包后的导入路径</summary>

使用 `from nhp import NewtonSolver, FrequencySweep, PeakTrack` 的脚本可以沿用。直接导入旧子模块的脚本请按下表迁移。

| 原路径 | 当前入口 | 适用任务 |
|---|---|---|
| `nhp.solver` | [nhp.local](nhp/local/) 中的 `NewtonSolver` 和 `LMSolver` | 在给定频率下校正一个解 |
| `nhp.solver` 的 `ArcLengthSolver`、`nhp.sweep` | [nhp.continuation](nhp/continuation/) | 扫频、扫参、追踪折返支 |
| `nhp.cubic_search` | [nhp.discovery](nhp/discovery/) 中的 `CubicSearch` | 寻找主支以外的解 |
| `nhp.peak_search`、`nhp.resonance` | [nhp.analysis](nhp/analysis/) 中的 `PeakSearch`、`PeakTrack` | 校正和追踪共振峰 |
| `nhp.sensitivity`、`nhp.stability`、`nhp.contact_stability` | [nhp.analysis](nhp/analysis/) 中的 `SensitivitySolver`、`StabilitySolver`、`contact_modes` | 求导与稳定性判定 |

</details>

<details>
<summary>智能体读取、漏记检查与离线网页生成</summary>

在仓库根目录运行下列命令。JSON 中每条记录包含 `date`、`topic`、`commit`、`url`、`summary`、`impact`、`verification`。修改数值方法时，写明工况、可核验的变化和仍未覆盖的范围。

~~~bash
python -m docs.changelog --json
python -m docs.changelog --check
python -m docs.build_pages
~~~

第一条从本文件导出 UTF-8 JSON，无需 Git。第二条用完整 Git 历史核对遗漏、重复和日期，列出可补写的提交链接。第三条生成离线 `CHANGELOG.html`。每次更新代码、算例、测试或文档后，在最前面补记本次提交。仅修改本日志的提交免记，避免循环引用。

</details>

## 2026-12-30 · 研习室随算法同步更新

**影响** [开发规范](AGENTS.md)要求新增或实质改进算法和计算技巧时，同批更新[交互课程](docs/academy/index.html)。讲义须关联实现、算例和测试，给出可复算对照、适用边界和自测，并在交付前核对网页。

**复核** 已核对规范中的课程链接和脚本路径。`node docs/academy/check.cjs` 通过，覆盖 131 节讲义、125 个实现模块、293 个算例入口和 25 个实验。本次只调整维护要求，未改变求解器或课程内容，未重跑数值回归。

- [9b54c16](https://github.com/tianshao1992/nhp/commit/9b54c16462df5fbc1a695030b067bdc947a1365b) Require NHP Academy lessons and checks alongside numerical changes

## 2026-12-30 · 合并主线与交互数值课程

**影响** 主线已包含合并点 5266a76 及后续求解改进。修整两处 Python 排版，未改变抽象语法树。[研习室](docs/academy/index.html)按六条路线组织 131 节讲义、25 个实验、6 项研究作业与 293 个算例入口。下载仓库后可离线操作。[课程说明](docs/academy/README.md)给出符号索引、首页频响和检查方法。输入数据和运行记录需单独保存。

**复核** 合并代码本机主测 1,618 项通过，两个可选输入测试及 23 个 CUDA 测试补测通过，合计 1,643 个标识。排版后 22 项相关测试通过，Linux CPU 回归 1,461 通过、182 跳过。运行 `python -m docs.academy.build` 复算两条教学曲线，`node docs/academy/check.cjs` 检查 125 个实现模块、820 处公式及 720 组实验参数。22 段课堂示例运行通过。两种浏览宽度下核对讲义、实验和算例页。算例库沿用已有研究，未将入口数量当成新试验数量。

- [b45645a](https://github.com/tianshao1992/nhp/commit/b45645af0b1fe612e96264cd7c14fba039939261) Teach NHP solvers through an offline interactive course, numerical labs and worked case index
- [59e7b35](https://github.com/tianshao1992/nhp/commit/59e7b354401c35dbd1a385c914ecef413c367c99) Normalize contact and impeller formatting for the merged CI gate

## 2026-12-30 · 短滑移在不同开离截面上的分辨率一致性

**影响** [局部时钟](docs/friction_shooting.md)按一个周期能出现的最粗绝对相位间距设置时长下限。只在 `local_contact=True` 时使用，默认路径保持原判据。

**复核** 三个摩擦模块 19 项测试通过。对同一开离弧两侧的近似初值，1e8 两处通过，1.04e8 两处均被时长下限拒收。加密延拓到 1e8，`--step 0.2` 对应的 74 行记录与调整前相同，包括一个未闭合的直接初猜。

- [2c59903](https://github.com/tianshao1992/nhp/commit/2c59903773a141125d5da08a750843673c5125fc) Use one conservative elapsed-slip floor across all open cuts

## 2026-12-30 · 解析极短滑移的闭合增量和局部计时

**影响** [双切向三自由度射击](docs/friction_shooting.md)增加显式 `local_contact=True` 和 `--local-contact`。粘着用闭合后的增量，滑移从零积累计时，保留原有开闭约束、能量和时长检查。默认路径不变。

**复核** 三个摩擦测试模块共 18 项通过。独立源码副本执行 `python -m papers.2003_friction_interface.friction_shooting --refine --local-contact --until 1e8 --step 0.2`，延拓 69 点到达目标。保留从 1e4 直接起算的一个失败初猜。固定两位小数起点在 1e8 加密下通过，2e8 仍被时长检查拒收。

- [106f4f8](https://github.com/tianshao1992/nhp/commit/106f4f8b586d18e89f2792fc0ce28006dd288500) Resolve short sliding intervals with optional local displacement and phase coordinates

## 2026-12-30 · 用两族的频率裕量检查简并

**影响** [20 叶盘](research/mistuning/blisk20.md)的 `check_family` 在排序前检查各节径两根的频率、残差和分离裕量。仅由舍入造成的正间距可能被拒收。残差半宽是筛查尺度，不能当作特征值误差界。

**复核** `python -m unittest tests.test_blisk20 tests.test_wave_mistuning tests.test_research_fem` 通过 24 项。固定单数值线程与公开输入运行 `python -m research.mistuning.blisk20 <folder> --stationary --rotating --solver pardiso`，静止和 10,000 rpm 的排名复核均通过。合成环体零扰动和非零扰动共 20 组对照中，四组舍入误判被拒收，其余通过。

- [ee2cde0](https://github.com/tianshao1992/nhp/commit/ee2cde0415bf28d608a196c5646c4be541dfe72b) Reject unresolved modal doublets before ranking the first blisk family

## 2026-12-30 · 将补偿 CSR 运算保留在 Warp 设备缓冲区中

**影响** `CompensatedCSR.apply_device(x, low, out, tail)` 在调用方管理的二维连续实双精度数组上执行。检查设备、类型、形状与输出重叠。CUDA 使用当前流，调用方管理缓冲存活、有限性与同步。原主机返回接口保留。

**复核** 本机 Warp CPU 与 CUDA 可用时运行 `python -m unittest discover -s tests -p "test_warp*.py"`，55 项通过，含输出所有权、部分重叠、非默认流和空矩阵。热环 3 种尺寸、3 种传输边界、两设备共 234 次制造载荷核对。计时范围见教程，未用常驻内核时间外推求解加速。

- [1c89ff3](https://github.com/tianshao1992/nhp/commit/1c89ff340fc30e78b225e2c197b47f2cf6b43cdd) Apply compensated CSR actions to checked caller-owned Warp buffers

## 2026-12-30 · 零预压支座的首次负滑移截面

**影响** `SlipWindow` 在指定重入与极小相位窗口内核查试粘力裕量。`slip_section` 将重入时刻导数纳入反力校正，并检查端口和回代运动。限于单支座、零预压，目标在容差带内时拒收。

**复核** `python -m unittest discover -s tests -p "test_impeller*.py"` 配备 TD-13 网格后 76 项通过。二阶解析算例 36 个非临界目标通过，10 个按设计拒收。H97 两次扫描累计 70 个通过、14 个拒收，已用 60 位精度核查通过点的局部相位。不能据此证明解支相接或动力稳定。

- [ee62f7d](https://github.com/tianshao1992/nhp/commit/ee62f7d43f870f93045a3dd5d121249e8fc6244a) Trace nearby contact equilibria using a signed incipient-slip margin

## 2026-12-30 · 本地 PDF 对照页先整批渲染再写入

**影响** `papers.source_pages` 先去重并检查从 1 起的文件页码，全部渲染成功后才写入选定图片。缺少最后一页时保留上次结果，给出失败页号。临时内存随该组压缩图总量增加，磁盘写入错误仍可能留下部分更新。

**复核** `python -m unittest tests.test_source_pages tests.test_paper_atlas tests.test_paper_atlas_studies` 共 26 项通过。以自制数字标靶执行 30 组实际页码表，84 张 JPEG 的正反码均正确。缺第 18 页的试验从更新 3 张变成 0 张。未使用或验证原文 PDF。

- [801de96](https://github.com/tianshao1992/nhp/commit/801de96130b4c4d6dfe854568ee459c2e08529eb) Finish rendering all requested reference pages before updating local paper images

## 2026-12-30 · 变载下块 PCG 响应复用与整块回退

**影响** `block_pcg(..., reuse=(B0, X0))` 用归一化旧载荷拟合当前列。仅在所有预测列按当前原式与缩放残差都达标时返回，否则保留冷启动的完整搜索空间和步数预算。原 `x0` 可用于剩余误差易于迭代的工况。

**复核** 运行 `python -m unittest discover -s tests -p "test_block*.py"` 的 28 项测试。固支链 `python -m research.sparse_solvers.load_reuse --size 120` 在 CPU 和 CUDA 上覆盖载荷张成空间、局部改载和单振型反例。16 种尺寸共 288 组代回过关，另有 320 组主机制造解检查。迭代步数不代表耗时。

- [4b096d3](https://github.com/tianshao1992/nhp/commit/4b096d34844a32f89651119b4a5b432e21f66e48) Check all projected loads before reusing a block PCG response basis

## 2026-12-30 · 稀疏平衡中的状态更新与乘积补偿

**影响** `compensated_add` 保留双分量向量或列块，`accurate_residual` 可用 `low=` 独立复核实 CSR。可选的 `CompensatedCSR` 在 Warp CPU 或 CUDA 上对实矩阵和实、复状态分别计算，保留两部分主机输出。现有求解器默认路径不变。

**复核** 已运行 `test_warp_compensated.py`、相关 Warp 与残差测试、教程示例和 `python -m research.sparse_solvers.compensated --size 1048576` 的 CPU 与 CUDA 对照。正定反例分别隔离乘积和更新误差。热环的零残差只适用于所构造的二进制输入。尾项仍会舍入，未做计时结论。

- [904c3bd](https://github.com/tianshao1992/nhp/commit/904c3bddd093225d571264c323749537521f803e) Keep sub-ulp updates through Warp CSR products and check against split host sums

## 2026-12-30 · 短滑移的时长和真实面板宽度

**影响** `replay_contact` 增加可选分辨率检查。保留原层数，必要时追加切换及邻段二分，计入滑移转粘着时前一面板和相邻两层的历史变化。未采到事件或层数不足则拒收。返回的网格宽度不保证发现所有事件。

**复核** 已用 H8 输入运行 `python -m unittest discover -s tests -p 'test_contact_*.py'`，175 项通过。补充 4 层假收敛反例和跨周期邻段检查。4 N H101 的 4096 点两种偏移从 22 层追加到 24 层后均通过时长门槛，峰力误差未随之消除。风格、两种离线构建与图表已核对。

- [095d0b4](https://github.com/tianshao1992/nhp/commit/095d0b455d5f3a41f518bc5282c8a6b8e52c1cb7) Resolve short slip intervals beyond apparent agreement of sampled histories

## 2026-12-30 · 固定局部位移的独立时域复核

**影响** 新增 `nhp.analysis.replay_contact`。单切向 Jenkins 接头必须有可采到的分离段，按受压弦长重置和推进，可在状态变化及裕量极值附近局部加密。记录点数、重复遍历、峰值和功。合集中的字节数按 UTF-8 统计。

**复核** 运行 `python -m unittest discover -s tests -p 'test_contact_*.py'`，161 项通过、9 项需另备 H8 网格。8 个专项覆盖闭式回线、重入、短接触与预算不足。19 个固定高阶运动各取四种网格，转向保护的 76 组均通过分段时间核对。结论不涉及动力稳定性。已运行风格检查与两种离线构建。

- [f2b197f](https://github.com/tianshao1992/nhp/commit/f2b197fa11561a0e76a4c1ec5d5bf14de3f19d4b) Replay opening Jenkins histories with local refinement at switches and turns

## 2026-12-30 · 极短接触的跨次重算与旧解复核

**影响** 新增 `StiffnessArc.replay`，核对原端口状态与求解设置，再在重建的线性场上局部校正反力。`joint.verify` 可直接对照旧端口位移与新全场接触历程。默认求解与原阈值保持不变。

**复核** 叶轮专项 68 项和文档关联 12 项通过。16 组 H1 扰动含 3 组输入越界拒收。三条 H97 零预压根在重建后仍通过各自的全场与事件核验。同一截断下的多根不证明稳定性或解集完备。

- [9ffec9b](https://github.com/tianshao1992/nhp/commit/9ffec9b72edf589205857bc74e914f3a86d92b95) Revalidate contact equilibria across independently rebuilt port fields

## 2026-12-30 · TD-13 四个 H97 截面的全场验证

**影响** 为零预压刚度回转路径增加可选的 `--verify`。每个目标从直流到第 97 阶恢复整环位移，复核组合载荷、压力、功平衡、接触切换与重投影反力。默认入口仍只求端口。

**复核** 隔离树的 64 个叶轮专项测试通过。用完整线性场实跑 `python -m research.mistuning.impeller_h97 FIELDS --verify --solver pardiso`，四个截面均通过。单调路径仍为 23/25 与 45/49。全场回代不判定跨阶收敛或动力稳定性。

- [d6235f0](https://github.com/tianshao1992/nhp/commit/d6235f0a03105ada71287a553f8d48726b5d426c) Recover and check all four independently continued H97 full-ring sections

## 2026-12-30 · 多载荷块 PCG 从已知位移开始

**影响** `block_pcg(solver, B, x0=X0)` 接收有限实数主机块并保留原输入。逐列用原方程的真残差和对角缩放残差验收。初始粗校正作用于缺陷，修正量加回后独立检查，必要时重启。零载荷返回零解。

**复核** 四段教学示例和 46 项本机 CPU、CUDA、PyAMG 专项通过。另用混合列比较 96 组，独立按原载荷复算。80 组达标，16 组一步预算未通过且全部正确拒绝。残差条件不提供软模态位移误差上界。

- [3d9902c](https://github.com/tianshao1992/nhp/commit/3d9902cef60e7d4572821d523c42bc7eef6c18fc) Support warm block PCG starts with per-load acceptance on the original system

## 2026-12-30 · 四周期响应中的相切与接触消失

**影响** 在 B05 四周期截面中用第二次接触的半角或自由极大值的间隙控制路径，连续回放核实最小周期，在相同频率重解单、双周期。相切截面保留空白稳定性判定。

**复核** 已用 45 和 75 位十进制复算 21 个截面，并在两侧各检查 41 次。`python -m unittest tests.test_grazing_four tests.test_grazing_double tests.test_grazing_window` 18 项通过。只覆盖预设接触次序的局部解。

- [9433e12](https://github.com/tianshao1992/nhp/commit/9433e127105f26e784ce8cf275fb52e759081bef) Track the loss of a contact over four periods and verify the shorter periods independently

## 2026-12-30 · 工业稀疏矩阵的完整收敛成本

**影响** 把 Utemp20m 的固定工作量与双残差达标分开比较。新增三组进程计时和收敛教学图，区分行指针分批、求解和进程开销，说明单载荷计时与多载荷复用的区别。

**复核** 复核同一制造载荷的六份长程诊断和每条递推轨迹。固定 16 步均未通过，步数上限 1,500 时六次均在第 507 步通过。启用 PyAMG 和本机 CUDA 后 `python -m unittest tests.test_residual_batches tests.test_pcg` 16 项通过。

- [9f6bddd](https://github.com/tianshao1992/nhp/commit/9f6bddd1cf7eeb1338360a143d28fc0725defa7f) Contrast fixed work with converged residual checks on the 20M row case

## 2026-12-30 · 下擦边附近的单周期与双周期对照

**影响** B05 允许连续两次接触的时长不同，按指定不对称度反求频率，用增广矩阵指数连续回放。增加同频单周期参照、开闭符号、最小周期与耗散行列式检查，示例依赖显式包含 mpmath。

**复核** 已执行 `python -m unittest tests.test_grazing_double tests.test_grazing_window`，12 项通过。对照 23 个截面各自 45、75 位十进制计算。仅适用于指定的横穿几何，失稳迹象本身不能确定下一阶周期。

- [4bdf03f](https://github.com/tianshao1992/nhp/commit/4bdf03f04cb25429c8f99d74504c0e22504ab51f) Resolve distinct one-turn and two-turn trajectories next to lower grazing

## 2026-12-30 · 合并后的复数回代与短接触交叉验收

**影响** 增加复动态刚度重分解后的转置方向复位、重复 CSR 输入不变性和接触初值预测、Krylov 求解、反力精修的交叉回归。另按原始扫频输入将 B05 下擦边示例的起始频率更正为 8π rad/s。

**复核** 启用 MKL_RT 后相关 34 项通过，未配置时两项新测试中仅 PARDISO 跳过。扩展对照各 84 条，非零频率下错误方向的最小相对残差为 0.00722，间隙事件的最大相位差小于 3e−11 rad。

- [5a703b3](https://github.com/tianshao1992/nhp/commit/5a703b38e9175b12c62c40ca945d5189a43e2dc6) Cover merged solver paths with complex CSR and event-pulse controls

## 2026-12-30 · TD-13 相邻阶柔度折返与三条 H97 历程

**影响** 用增广运动和反力方程跟踪新一阶柔度的局部极大值，并加入从 H98 独立降阶后原路返回的对照入口。辅助柔度与结构载荷分开记录。

**复核** 隔离副本 61 项叶轮回归通过。H2 的独立积分与切线核对，H98 辅助曲线的两种步长均回到 26 事件的 H97 截面。由 H98 降阶所得 H97 为 24 事件，返回后反力差小于 1e−8 N。三种接触历程的耗能相差最高约 34%，不推断跨阶收敛或稳定性。

- [352efe4](https://github.com/tianshao1992/nhp/commit/352efe4827b98e7f6499d79ede7aa01501d50a6d) Follow the last-harmonic compliance fold with coupled motion and reaction corrections

## 2026-12-30 · 扇区叶冠复相位示例的导入路径

**影响** 扇区示例从 `nhp.models.ndcsi4` 直接导入节距、连接、迹矩阵与叶冠映射，并指向实际实现。修复从运行脚本导入未导出的 PITCH 时中断，计算式与符号约定未改动。

**复核** 在两份输入网格摘要核对通过的隔离副本中执行原段落的修订示例，三阶单节径的映射矩阵形状为 48 × 1560。重新构建离线文档与合集。

- [2d4a940](https://github.com/tianshao1992/nhp/commit/2d4a940c77871c120feb9463e870dec6635b48df) Import pitch and shroud maps from the sector model in the worked example

## 2026-12-30 · 单边限位下擦边的同频与时域复核

**影响** 新增 B05 局部半角反求、接触窗口检查、分段时域闭合与周期矩阵，另将大矩阵分批对照纳入离线合集。保留通用扫频原结果。模型固定为单位质量、阻尼 0.4、刚度 40、间隙 10 与 1e8 限位。

**复核** 在自带参考表的隔离副本执行相关 51 项通过。`python -m research.stiff_contact.grazing --csv lower-window.csv` 计算 33 个同频截面。在擦边以上 1e−4 rad/s，H31 平均力相差约 1.22%，时域轨道有强放大方向。原扫频末段 39 点同频核对，H21 另 1 点位于拒绝区。

- [c3543bc](https://github.com/tianshao1992/nhp/commit/c3543bcfefaa2f8f5230f08143c38ad1442e2b87) Resolve the lower grazing branch by interval inversion and independent periodic propagation

## 2026-12-30 · 大规模稀疏残差的 CSR 行批次

**影响** 四条分批路径先在 Python 整数域判断尾界，再用行指针同类型的键二分查找，避免 int32 指针在每批中重复扩宽。分批次序、整行约束、舍入复核与双残差标准保持原样。新增大规模制造载荷的分阶段对照。

**复核** 运行 `python -m unittest tests.test_residual_batches`。本轮六模块 85 通过，禁用显卡的 5 项另计。Utemp20m 交替三组单线程对照，16 步轨迹和非计时字段一致，建立中位 260.02 降到 8.08 秒，迭代未见提速，两版均未达到目标容差。

- [831e2eb](https://github.com/tianshao1992/nhp/commit/831e2eb3151573e9a03f98655928ec082751c23f) Avoid widening the full CSR pointer array on every residual batch

## 2026-12-30 · 相邻谐波阶的往返与接触耗能核对

**影响** 为零预压 TD-13 固定刚度试验增加末阶柔度延拓、切线初值开关与逐步 CSV。两侧独立建立初始解，降阶须重解保留系数并核验反力和切换历史。

**复核** 隔离运行 `python -m unittest discover -s tests -p 'test_impeller*.py'` 共 55 项通过。按 `docs/impeller_transfer.md` 的四条命令逐一计算，H96 与 H97 均能返回各自起点，接触耗能差约 12.69%。不能据此判定截断收敛或稳定。已检查代码风格并重建单页指南与离线网页。

- [c7a7d27](https://github.com/tianshao1992/nhp/commit/c7a7d27552fd0eb254c8f5462407222b49e82803) Trace and verify reversible transfers between neighbouring TD-13 harmonic orders

## 2026-12-30 · 保留最高刚度的拒收记录

**影响** 论文图册对最高试算刚度先配对反力，再分别展示状态、反力回代差与整场残差界。缺项及重复项继续报错，未决行单列，不改变求解器和验收条件。

**复核** 运行 `python -m unittest discover -s tests -p 'test_paper_atlas*.py'`，22 项通过。使用两个固定版本的 2003 年摩擦界面表复核，一版直接回放反力超限，另一版两者均通过。见 `docs/paper_atlas.md`。已重建单页指南和离线网页。

- [53f72c7](https://github.com/tianshao1992/nhp/commit/53f72c7945654d51216860230da1866e7225651b) Pair peak stiffness records before filtering rejected reactions

## 2026-12-30 · 接触停阶前覆盖已知模态频带

**影响** `AdaptiveContact` 增加可选的 `probe_through`。在 H 阶准备停阶时，试探到 `max(H + probe, probe_through)`，默认沿用相对宽度。以 Fourier 基频换算阶次，试探只能否决停阶，不能替代平衡解。

**复核** `python -m unittest discover -s tests -p '*contact*.py'` 共 224 项通过。`docs/contact_survey.md` 中的 39 组分段时域核对全部复算。固定向前 16 阶仅 31 组通过，试探至少到已知模态并向前两阶后 39 组通过。低阻尼共振特意加密，比例不代表其他模型。已重建离线指南并检查代码风格。

- [366cd3c](https://github.com/tianshao1992/nhp/commit/366cd3c3e673c7e06106fbd96e5c78b6b6473f7a) Cover known modal bands before accepting a contact truncation

## 2026-12-30 · 按提交重建论文技术页并核对两版计算

**影响** 新增 `papers.atlas_run`、`papers.atlas_experiments` 及 `papers.atlas`。按固定源码和输入生成技术说明、定量图表和未通过的原始记录，区分进程成功、收敛与验证状态。

**复核** 已在 25980b7 的 47 个主入口与 34 个扩展回执副本上离线重建图册，保留擦碰旧故障。6 个相关测试模块 35 项通过。详见[按文献复算与跨版本对照](docs/paper_atlas.md)。

- [48bd364](https://github.com/tianshao1992/nhp/commit/48bd364909c6e729e3687bdf177e72eb37d5cd6a) Build reproducible paper demos and compare matched FEM and research cases by revision

## 2026-12-30 · 从位移导数定位擦碰相位，避免高阶闭合通道漏极值

**影响** 在 2018 稳定性边界与 2022 试验对照中共用 `papers.response.turning_phases`。位移过零的分割点只用于开闭判别。求最小位移与擦碰初值时，改求导数的换号相位。

**复核** 9 个相关模块在含固定 H8 网格的隔离副本中 47 项通过。H15 全负位移反例的最小试探力由正值修正至 −0.016 N。见[条件、适用范围与命令](docs/turning_phases.md)。

- [76c31cd](https://github.com/tianshao1992/nhp/commit/76c31cdee8124b72168c4d8dff034a68764ae64b) Locate displacement extrema independently of high-order contact zero crossings

## 2026-12-30 · 用反力与切线方向复核刚度回转和独立接触解支

**影响** 新增 TD-13 两方向接触端口的弧长研究工具、带闭式参照的 H1 局部加密示例和 H97 零预压独立截面。单调路径和默认求解器保持原状。

**复核** 已运行 `python -m research.mistuning.check_impeller_arc --output turn-study` 等价的新目录复算。对有网格的八个相关模块共 48 项回归，H97 两遍重建得到相同的四个截面。见[回转](docs/impeller_arc.md)与[独立路径](docs/impeller_h97.md)。这些端口解不能证明跨阶收敛、全场平衡或稳定性。

- [799949b](https://github.com/tianshao1992/nhp/commit/799949b6c35505d1302a23f75c4eb7d3e818f074) Track turning contact branches with reaction checks and reproduce four TD-13 H97 sections

## 2026-12-30 · 固定界面多阶惯性修正与物理坐标核验

**影响** [固定界面降阶](docs/fem.md)增加 `correction_order` 和 `max_basis_bytes`。沿用未指定阶数时的 `enrich` 行为。增阶复用一次分解，去掉相关方向，限制输出基的保守内存上界。临时块和分解内存另计。

**复核** `python -m research.cuda_fem.correction_order` 在四个频率比较七种阶数，高频仍可有明显场残差。`python -m unittest tests.test_correction_order tests.test_fem_reduction tests.test_pardiso` 在启用 cuDSS 与 oneMKL 的环境中通过 42 项，含秩亏后的设备回代与独立物理坐标检查。

- [6d7f2cd](https://github.com/tianshao1992/nhp/commit/6d7f2cdf49547079f0f8ad38b15c34a48620590a) Add rank-aware dynamic correction orders with one sparse factorization and verified GPU transfers

## 2026-12-30 · 恒法载的最优预压与独立时域复核

**影响** [两段解析传播](docs/constant_preload.md)将周期波形峰与基频幅值的最优预压分开核验。假设半波反对称，连续下降的半周期内只由粘着转入滑动。

**复核** `python -m papers.2006_direct_resonance.optimal_preload --output study-preload` 复算两类目标及 84 个固定预压峰。波形峰最优预压 445.9875，与 H10 的差约 0.0345，仍不能解释文献 475.3。`python -m unittest tests.test_paper_optimal_preload` 3 项通过。

- [e76cc15](https://github.com/tianshao1992/nhp/commit/e76cc15aae4425f18c6edae6b6f498d1a0897710) Check the friction optimum with analytic stick-slip arcs and independent time stepping

## 2026-12-30 · 限位反力、同阶平衡与时域回放

**影响** 新增 [单侧与双侧限位的分段积分和时域检查](docs/stop_balance.md)，对比位移、力坐标校正、带外有效值与一个周期的返回误差。保留自由响应起步失败及逐阶补零成功两条路径。该算例使用 CPU。

**复核** `python -m demo.stop_balance` 复算 12 组，单侧限位带外反力有效值之比从 H1 的 75.46% 降至 H63 的 0.62%。`python -m unittest tests.test_stop_balance tests.test_refine_reaction tests.test_gap_krylov` 16 项通过。该对照不证明解支唯一或稳定。

- [a3a28b7](https://github.com/tianshao1992/nhp/commit/a3a28b7ab6b43cd16422aaddd4eea9a49b657e88) Cross-check stop reactions against piecewise integration and time-domain return errors

## 2026-12-30 · 恒法载摩擦的单向滑动

**影响** [高能碰摩](papers/2019_high_energy_rubbing/README.md)在全滑速度充分界与严格残差同时满足时结束校正，再按原方程复核。单进程复算可用 `--workers 1`。

**复核** `python -m unittest tests.test_paper_rubbing` 四项通过。余弦激励 cos20 在 14 rad/s 的独立全滑解与数值解相符。混合粘滑、临界速度或未达标的非有限试探不得按该条件接受。

- [25980b7](https://github.com/tianshao1992/nhp/commit/25980b7cbc0399e6a7515a6d14e0c6f1853c88fc) Accept certified full sliding before nonfinite trials in the high-energy rubbing sweep

## 2026-12-30 · 高阶限位的极短接触弧

**影响** [短弧投影](docs/short_arc.md)对满足单峰和弧宽限制的轨迹在极值附近积分，保留移动端点的导数。一般多窗口、采样和 Warp 路径不变。

**复核** `python -m demo.gap_short_arc` 复算 56 例的反力、接触时长比、切线与曲率。高阶反力最大相对误差约 2.16×10⁻¹⁵ 以内。`python -m unittest tests.test_gap_short_arc` 覆盖符号、非零末阶、补零和周期切口。数值极限核查不能推断实测接触状态。

- [0e63a06](https://github.com/tianshao1992/nhp/commit/0e63a06c2bfe0b930e4f8d27db8f1cc152a30fb1) Resolve short grazing pulses and their derivatives in multiharmonic stops

## 2026-12-30 · 叶盘扫频、接触校正与稀疏求解合并

**影响** 保留 [整环快照](docs/snapshots.md)、[极硬接触力缺陷](docs/reaction_refinement.md) 与 [事件限位迭代](docs/contact_krylov.md) 两侧的实现和测试。实对称刚度输入先装配重复项，复数频响保留非对称项。PARDISO 每次求解单独选择普通、转置或共轭转置算子，默认普通求解。更新故障重试的测试替身，使它同时核对默认算子。

**复核** 合并后运行 19 个模块的 180 项专项检查，包含 oneMKL 实际分解、失效状态、力坐标校正、叶轮刚度和端口恢复。最小复测可用 `python -m unittest tests.test_pardiso tests.test_pardiso_inputs tests.test_receptance tests.test_refine_reaction tests.test_gap_krylov`。运行库相关用例需指定 `MKL_RT`。整库和实际算例的证据单独统计。

- [5266a76](https://github.com/tianshao1992/nhp/commit/5266a767cd2dcd7b0d7b006269756eae2c766d87) Integrate stiff-contact and rotor studies with Warp, sparse solvers and event contact

## 2026-12-29 · 极硬接触的相邻阶次对照

**影响** [TD‑13 刚度延拓](docs/impeller_stiffness.md)新增 H96、H97 的独立路径。1.5 N 时轴向基波差约 0.10%，耗能差约 16%。尚未确认同支收敛。

**复核** 按文末示例用 98 个线性场分别执行两个阶次的 `path`，只在末点执行 `polish` 和 `verify`。六个已完成末点通过整环复核。零预压 H97 两种方法都只完成 23/25 个目标。重建离线手册，求解器未改。

- [f4feabe](https://github.com/tianshao1992/nhp/commit/f4feabe78292751359e39163b0f12ee00af79c91) Compare neighboring harmonic orders and retain failed zero-preload paths

## 2026-12-29 · 保持法向试算力的刚度预测

**影响** 新增 `nhp.harmonic.newton_seed` 和 [TD‑13 刚度延拓](docs/impeller_stiffness.md)。旧解缩放法向谐波后在新刚度下一步预测，失败重试并按对数步长二分。给出完整事件、反力带外份额和末点物理场核验。

**复核** `python -m unittest discover -s tests -v` 在 Linux 单线程 CPU 运行 1229 项，1203 通过，26 项因 CUDA 或可选数据与软件跳过。H23、31、47 对照 25 个目标点和四轮计时。H95 预测路径的三个预压通过整环验算，普通 4 N 延拓未走完。截断双解与峰力仍须独立增阶核对。

- [e131d16](https://github.com/tianshao1992/nhp/commit/e131d16330e5a69fda993b0631c0fcb3d8d46f56) Predict stiff contact paths by preserving trial load and distinguish converged motion from force bandwidth

## 2026-12-29 · 叶轮端口与平台阻尼器试验

**影响** PARDISO 支持普通转置。互易叶轮用一次分解处理正负行波，加入轴向惯量和假想同转摩擦支座。新增两套出版方输入的核对，区分平均减振和单叶增幅。详见[叶轮](docs/impeller_joint.md)与[逐叶实测](docs/rig_measurements.md)。

**复核** 运行 `python -m unittest tests.test_pardiso tests.test_impeller_mass tests.test_impeller_joint tests.test_rig_measurements` 等专项。7 个 H23 工况重建物理场和切换事件，比较两类切线及周期功。读图保留 3 档半径和 4 组留出，18 叶数据逐列核对均值后拒绝直接导入。两套试件均未用于标定叶轮支座。

- [f3768ee](https://github.com/tianshao1992/nhp/commit/f3768ee0cfd9e00692398c4e8790e17ebf70b4c1) Audit ARIAS blade-level damper peaks and modal inputs against published measurements
- [df001cb](https://github.com/tianshao1992/nhp/commit/df001cb788adeca0f141e4593cbc0a5283154e63) Reuse reciprocal wave factorizations and verify impeller inertia and friction in physical coordinates

## 2026-12-29 · 整环选频和竞争峰复核

**影响** 增加 `nhp.fem.snapshots` 和 Rotor 67 整环加权选频、材料换位后的整环重平衡与逐叶物理频率导数。弱载荷在 QR 压缩前独立投影。近邻驻点核对两个尺度的斜率，发现网格值更大时再作物理验证。

**复核** 运行 `python -m unittest tests.test_snapshots tests.test_material_tangent tests.test_wave_mistuning` 等共 124 项。见 [整环快照](docs/snapshots.md) 的 902 点对照、210 个排列与计时版本。静止盘、热态假设和厂商对照分列，检查网格可见峰仍不能证明解的完备性。

- [b333853](https://github.com/tianshao1992/nhp/commit/b3338532feb7945db21f3b507cefcf55349a5328) Reduce repeated whole-annulus solves and check competing peaks on individual blades

## 2026-12-29 · 极硬接触回代的力缺陷

**影响** `nhp.harmonic.refine_reaction` 在已知端口解附近校正独立的反力。`nhp.analysis.switch_change` 核对切换事件。位移求解默认行为不变。

**复核** `python -m unittest tests.test_refine_reaction tests.test_receptance` 覆盖闭合大刚度、非对称柔度、复数响应和小振幅接触切换。闭合段的回代力差从 1.137e-5 降至 1e-9 N 以下。仅验证指定阶次的局部平衡，仍需跨阶核对峰力和耗能。

- [6224dca](https://github.com/tianshao1992/nhp/commit/6224dcab396412f71fcbaac8b01e45a39b12ed4b) Refine stiff contact reactions in force coordinates and recheck motion and event timing

## 2026-12-29 · 94 叶汽轮机的整数行波与瞬态放大

**影响** 新增 `research.mistuning.lp350` 和 `docs/lp350.md`。从开放论文 XML 读取表 1–3，区分原始角度、周期闭合、斜率假设和单族失谐包络。

**复核** 分别运行 `python -m unittest tests.test_lp350` 与 `python -m research.mistuning.lp350 research/mistuning/results/lp350.xml --gain`。94 叶的 45° 无法整环闭合，同一 2% 假设偏差用两种插值所得增长率异号。909 项阻尼平移对照最大相对差低于 2.76e-14。未获得实机矩阵或实测失谐。

- [2666336](https://github.com/tianshao1992/nhp/commit/2666336d92d0bc5e8284d635e117436b5ec97169) Test phase closure and transient amplification on a 94-blade steam turbine

## 2026-12-29 · 端口整数编号和重合限位的平衡验收

**影响** [限位端口](docs/contact_krylov.md)在读入位移与装配反力时按整数索引处理字节数组，避免误当掩码。解析与自动微分的事件限位拒绝非有限间隙或刚度。双侧间隙为零时精确保留线性关系，单谐波接近半周期的积分改用余弦比计算半角。

**复核** 本机已运行 `tests.test_port_indices`、`tests.test_gap_krylov`、导数与场重构等八个模块 63 项测试。原两端口算例漏算第一端口反力，现与整数列表和独立恢复相符。单位载荷、重合限位且总动刚度为零的反例现在拒绝。极端病态问题仍需独立回代，单谐波的闭式精度不能外推至多谐波。

- [c8d1b95](https://github.com/tianshao1992/nhp/commit/c8d1b95460227158782d8ab4cb2ca3866bb980cb) Preserve integer port IDs and exact coincident stops in contact equilibrium

## 2026-12-29 · 有限扫速、应变和叶尖信号的独立对照

**影响** 合入主线的 [Diamond 变速穿越共振研究](docs/diamond.md)。在独立编码器与应变、叶尖通道上区分扫频滞后与峰位差。同步更新高阶接触、事件限位和变速试验的阅读入口与离线合集。

**复核** 合并后已执行 `tests.test_diamond`、`tests.test_gap_krylov`、`tests.test_gap_first_harmonic`、`tests.test_contact_harmonics` 和 `tests.test_receptance`，共 45 项通过。新增 6 项使用合成数据。合并验证未重跑 252 次公开台架记录，真实试验复算需要 DuckDB 和原始数据库。

- [d819d97](https://github.com/tianshao1992/nhp/commit/d819d971dfdd6405e782e1ab3ccd7d7efc1efdfc) Merge main through f2d9607 and verify finite ramp and event contact regressions

## 2026-12-29 · 升降速穿越共振与叶尖定时

**影响** 增加五叶盘台架应变包络、恒频与变速单极点模型、跨每转基准的探头配对。按扫速分组比较频率，绝对位移仍缺标定。

**复核** 运行 `python -m unittest tests.test_diamond`。按 `docs/diamond.md` 用公开数据库复算 252 段，比较三档窗宽。双探头独立核对第 5 片的叶位。

- [f2d9607](https://github.com/tianshao1992/nhp/commit/f2d9607fb222f324b29372f5e86711ca70a8b7ef) Test finite ramp effects on 252 public blisk resonance passages and align independent tip signals

## 2026-12-29 · 限位端口的高阶力和切线乘积

**影响** [Newton–GMRES](docs/contact_krylov.md) 现在支持解析事件积分的 `Gap` 与 `DoubleGap`。通过 `krylov_order=0` 启用无预条件校正，或选正的低阶预条件。闭合弧按侧累加谱，作用于全部保留阶次，允许端口子集和乱序力元。默认稠密路径及 Warp 入口保持原样。

**复核** 已执行 `tests.test_gap_krylov`、`tests.test_receptance`、`tests.test_contact_harmonics` 等 23 个模块的 175 项测试和 129 阶示例。低阶截断可能令预条件器奇异而全阶系统仍可求解，程序保留失败原因。未把迭代收敛当作升阶收敛或稳定性判断。

- [8949db5](https://github.com/tianshao1992/nhp/commit/8949db541ff68a3d737069a5215bb58733283015) Apply event stop tangents by convolution in full-band Newton-GMRES

## 2026-12-29 · 单谐波擦边的小弧积分

**影响** [单侧与双侧限位](docs/algorithms.md) 的事件法在只保留直流和基波时直接对较短的活动弧或开弧积分。临界处从原始输入判断接触，解析与自动微分均保留切线变化。默认采样法及更高阶求根路径不变。

**复核** 已执行 `tests.test_gap_first_harmonic`、`tests.test_analytic_derivatives`、事件复用及接触射击等 18 个模块的 127 项测试。单位余弦与比 1 小一个浮点间隔的限位之间，原自动微分结果为零，新版反力基波与高精度公式一致。端点不可分辨及精确擦边的高阶导数仍受限制。

- [e2638dd](https://github.com/tianshao1992/nhp/commit/e2638ddaf1c3ecd00f387a61b239b7f2d4bb1737) Resolve first-harmonic stop forces and tangents at binary64 grazing

## 2026-12-29 · 双侧限位的事件积分与移动交点导数

**影响** [双侧限位](docs/algorithms.md) 可传 `DoubleGap(..., integration="event")`。上下两侧分别定位和积分，解析切线与自动微分都支持。默认仍为采样法。重合限位在静止状态保持线性位移切线。

**复核** 已执行 `tests.test_double_gap`、`tests.test_analytic_derivatives`、事件复用、间隙骨架、接触射击等 14 个模块的 95 项测试。32 点漏采两处接触的反例中，事件法的反力基波和振幅导数与闭式公式一致。高次截断误差仍需独立核对，擦边时高阶导数可能奇异。

- [8a561d8](https://github.com/tianshao1992/nhp/commit/8a561d807f935fd86ecf9ed7e96ce1065a280841) Integrate symmetric gap contacts and moving tangents between Fourier samples

## 2026-12-29 · TD‑45 筛查与独立核验共用物理频率

**影响** [排列筛查](docs/rotor_batch.md)识别与额定等距网格逐点吻合、未出现重合的低精度副本。非标准输入保留实际频点，超出频带时拒绝。残差和峰值复核使用相同的双精度频移，不改变通用凝聚接口。

**复核** 已运行 `python -m unittest tests.test_batch_band tests.test_condensed_band tests.test_wave_mistuning tests.test_wave_feedback`，34 项通过。另以四波两模态合成模型在 CuPy 上验证主机与设备网格、单精度与双精度输入、混合与双精度求解。拒绝 251 点缩为 118 个不同值的半精度网格。

- [d732a48](https://github.com/tianshao1992/nhp/commit/d732a48b5a6715a71dbeffc108b73ec57317b5fe) Use one TD45 screening grid for batched, direct and reconstructed responses

## 2026-12-29 · 近共振时的接触切换与动刚度相消

**影响** [接触谐波](docs/fem.md) 在刚度和惯性相减后恢复频率平方与质量乘积的低位。场平衡存在相消风险时直接按原始矩阵复算实部、虚部及载荷范数。显式端口的位移相容与独立力回放要求保留。

**复核** 已执行包含 `tests.test_contact_harmonics`、接触解支、射击、谐波自适应、端口预报、Warp 接触及有限元残差在内的 14 个模块，148 项通过。覆盖旧响应列误收、阻尼复载和双侧间隙。32 点一阶投影与独立接触支一致，仍需核对高次谐波和时间离散。

- [7ce98c8](https://github.com/tianshao1992/nhp/commit/7ce98c82ded11f28dc9c43488233814389b67453) Preserve sub-ulp detuning and verify contact forces on the original pencil

## 2026-12-29 · 固定界面降阶的静力、模态与惯性修正验收

**影响** [Craig–Bampton](docs/fem.md) 逐列估计稀疏乘法的舍入风险，必要时从原始刚度、质量及耦合块复算缺陷。仍按原容差验收。极硬弹簧可能使双精度物理位移无法达到给定容差。

**复核** 已运行 `python -m unittest tests.test_fem_reduction tests.test_residual tests.test_pardiso tests.test_shifted tests.test_reduction_benchmark tests.test_example_reduction`，含 cuDSS 的 68 项通过。用有理数核对实际返回的两点位移，并覆盖动态修正误收、模态误拒和非整乘积。此检查不替代降阶截断收敛性验证。

- [c7e6750](https://github.com/tianshao1992/nhp/commit/c7e6750421b0bfa5994ccde65ec08cad59dd8b86) Replay cancellation-prone Craig-Bampton columns against original sparse equations

## 2026-12-29 · 用插值上界筛除低峰，按通道保留双精度胜者

**影响** `grid_peaks` 使用五点功率上界跳过不可能反超的局部峰。同分取较早频率，近并列用非负双精度位序归并。减少多峰 CPU 工作量和得分暂存，未分辨的窄峰仍须加密。

**复核** 已运行 `python -m unittest tests.test_batch_band tests.test_condensed_band tests.test_contact_peaks tests.test_peak_scaling tests.test_peak_search tests.test_shroud_peaks tests.test_wave_feedback tests.test_wave_mistuning`，69 项通过。NumPy 与 CuPy 分别对照旧版，覆盖近并列、筛选反例和次正规数。驻留 GPU 的耗时可能增加，见 [计算与计时范围](docs/rotor_batch.md)。

- [a2bb302](https://github.com/tianshao1992/nhp/commit/a2bb3029cf6ecfb424311ddb3633f6a5fc210774) Bound quartic peak gains and reduce competing crests at full precision

## 2026-12-29 · 同一测点的多个共振峰与短时滑移复核

**影响** [批量峰值细化](docs/rotor_batch.md)先比较同一测点的网格可见局部峰，再跨测点排序。原始网格结果保留。上一版把每个通道内的次高样本都排除了，可能丢掉较高的连续峰。同步叶冠漏滑后的独立加密回放。

**复核** `python -m unittest tests.test_batch_band tests.test_condensed_band tests.test_contact_window_rotor` 对应的两组检查分别通过 67 和 27 项。本机和 A40 均核对 NumPy 和 CuPy。合成双峰 251 点时，对照传递函数驻点，主控从误判的通道 2 恢复为通道 1，峰频相差约 8.23 × 10⁻⁶ Hz。51 点仍会选错峰区，极近并列仍须用驻点复核。原整盘样本未按新方法全部重算。

- [6028fed](https://github.com/tianshao1992/nhp/commit/6028fedeeebf54b0c1eb670f123cc4d88967ec3d) Merge main through 0eda0d9 and verify short-slip replay refinement
- [3f2699d](https://github.com/tianshao1992/nhp/commit/3f2699ddf9e359266d49087f385ec6ec0a87db40) Refine competing visible resonances before ranking blade response peaks

## 2026-12-29 · 航空燃机叶轮与失谐叶冠时域复核

**影响** TD-13 扇区新增曲边网格检查、两种绑定和移位频响对照。八叶盘按接头记录漏检，显式启用步数加密时在首次错序后要求连续两档同序。

**复核** 运行 `python -m unittest tests.test_curved_t10 tests.test_impeller_response tests.test_contact_window_rotor`。见 `docs/impeller_response.md` 和 `research/mistuning/contact_window.md`。移位法对照相同模型，网格和绑定仍有偏差。截面统计与条件返回谱不证明全阶稳定或解集完备。

- [5a24cb2](https://github.com/tianshao1992/nhp/commit/5a24cb2f9b2095acf746f7465a02bdb5af263f13) Refine independent shroud replays after missed slip and compare 200 section states
- [43996c3](https://github.com/tianshao1992/nhp/commit/43996c3068b513e51f701ba36b06871dc3978271) Check curved impeller elements, prestressed modes and shifted frequency response against TD13

## 2026-12-29 · 面积参考相消、接触验收与叶轮频响

**影响** [双切向接触](docs/distributed_balance.md)在弱参考基波下用缩放的乘积拆分复算面积加权相角，复用稀疏残差的乘积算法。导数与回溯不直接对极端幅值平方。普通回放和带切线的校正使用同一补偿加减法。同步主线[叶轮曲面单元与频响](docs/impeller_response.md)。

**复核** `python -m unittest tests.test_distributed_balance tests.test_warp_distributed tests.test_residual` 对应的扩大组中，首轮 193 项通过，7 项 CUDA 另行补齐，同时复核 4 项 Warp。四点均值相消时，8 至 256 步与固定相角参考的反力系数一致。严格和宽松两档容差与有理数参照相符。验收补偿不覆盖矩阵向量乘法内部误差。另以叶轮、移频与凝聚等 48 项检查合并结果。

- [27da58a](https://github.com/tianshao1992/nhp/commit/27da58ab5dc3b337d87edab70a743474cd4cdeb4) Merge main through 43996c3 and verify curved impeller elements and shifted solves
- [c591942](https://github.com/tianshao1992/nhp/commit/c5919425bd3b65972fe8ef2aef9999db11e28030) Stabilize weak phase references and reconcile replay with Newton acceptance

## 2026-12-29 · 失谐整环候选排序与争峰复核

**影响** 固定质量和载荷时，批量计算小型频带矩阵，按叶片插值后对争峰候选做极点法复核。保留网格边界、相邻近峰及精度不足的风险说明。

**复核** 运行 `python -m unittest tests.test_batch_band`，对照 `docs/rotor_batch.md` 复算三种工况。计时仅涵盖固定降阶空间的候选筛选，物理平衡与重建另验。

- [5b30e8d](https://github.com/tianshao1992/nhp/commit/5b30e8d8ee2a1d6ce5d67cb2fdbc28843f5b1d53) Batch mistuned frequency pencils and refine competing blade peaks on CPU and GPU

## 2026-12-29 · 窄带频移精度与批量扫频

**影响** [窄带凝聚](docs/rotor_peak.md) 在换算平方角频率前统一频点和端点的精度，拒绝平方后退化的频带。近共振时只看消去块的截断余项可能漏掉频移误差。合入[批量求解](docs/rotor_batch.md)和竞争峰细化。

**复核** `python -m unittest tests.test_batch_band tests.test_condensed_band tests.test_wave_mistuning tests.test_wave_feedback` 通过 27 项。另在合入批量实现前完成含窄带在内的 51 项检查。1675 Hz 两阶例中，损耗为 10⁻⁵ 时单精度频点原复响应相对误差为 1.14%，修复后与解析值一致。受控模型不能推断实际整盘峰值变化。此处只复核批量 CPU 路径。

- [882c182](https://github.com/tianshao1992/nhp/commit/882c182427b698743aeea514a488423c6f37ce2a) Merge main through 5b30e8d and verify single and batched condensed frequency solves
- [fb5c6fa](https://github.com/tianshao1992/nhp/commit/fb5c6fa47ab85434faad4231675e775e5a82af13) Evaluate condensed frequency shifts in double precision at resonance

## 2026-12-29 · 弱散热长行的稀疏残差验收

**影响** [主机逐列复核](docs/fem.md)同时考虑 CSR 行长、绝对项和、对角尺度与通过边界的距离。PCG、块 PCG 与 Schur PCG 共用两个预估系数，必要时逐项补偿。原有迭代乘法、默认容差和返回接口不变。

**复核** `python -m unittest tests.test_residual tests.test_pcg tests.test_block_pcg tests.test_schur` 覆盖冷启动、均温热启动、线性相关列、零列、一步预算和短行临界舍入。以有理数逐项重算 129 节点热网，修复后通过的原始相对残差均小于 2.12 × 10⁻⁹。扩大组首轮 136 项通过，9 项 CUDA 另测通过。79,841 阶钢轨的单列和四列对照均未触发补偿，筛选与复核有额外成本。

- [7d84561](https://github.com/tianshao1992/nhp/commit/7d84561252c998fcbd124d16179734f9c23be1c5) Recheck PCG and Schur residuals when CSR row accumulation can change acceptance

## 2026-12-29 · 双切向小力闭合、摩擦圆与直流偏置

**影响** [离散返回和解析切线](docs/jenkins_tangent.md)按点或闭合弧缩放微小切向力，分开检查法向擦边、滑移和闭合。切向直流先留作粘着投影的目标，周期滑动和重接使用去直流的振荡量。[双圆盘初值](docs/jenkins_closure.md)的旧偏置对照按新坐标复算。法向幅值由 `hypot` 计算。接口保持不变，连续积分未应用分点缩放。

**复核** 四步圆周解的假粘着曾产生零平衡残差，峰值切力却达三倍半径。修复后拒绝该点，正确自由响应从九成振幅起步三次校正收敛。运行 `python -m unittest tests.test_jenkins_closure tests.test_jenkins_tangent tests.test_warp_periodic tests.test_distributed_balance`，含二阶横向扰动、开离、远距离投影和极端法向振幅。扩大回归 121 项通过，另在 CUDA 上实测 4 项。只核实指定离散支与相应导数。

- [b02171f](https://github.com/tianshao1992/nhp/commit/b02171f36f93e92fa86a2879c1ba0e579d3ff365) Separate shear bias from cyclic motion and project stick means without cancellation
- [07735e2](https://github.com/tianshao1992/nhp/commit/07735e2f149886441719087f3cb444277153d819) Scale sampled friction disks per point to reject false stick and false Newton convergence

## 2026-12-29 · 叶冠开离、热态材料与双燕尾接触路径

**影响** 合入[短时开离与周期解](research/mistuning/contact_window.md)、[热态 Rotor 67](docs/rotor_material.md)、[双燕尾接触路径](research/mistuning/botto_path.md)及[模态修正](research/mistuning/botto_ritz.md)。TD-45 归档读取的主线与本分支补丁相同。两次合并都保留了双方的开发历史。

**复核** 启用公开 H8 网格与双燕尾原始输入。`python -m unittest tests.test_botto_path tests.test_botto_ritz tests.test_botto_static tests.test_botto_friction` 通过 20 项。`python -m unittest tests.test_material_tangent tests.test_contact_window_rotor tests.test_contact_return_rotor tests.test_contact_survey_rotor tests.test_mistuned_contact tests.test_contact_path` 通过 47 项。材料切线中的合成算例验证离散实现，未独立重算全部热态与周期支研究数据。

- [c8edafc](https://github.com/tianshao1992/nhp/commit/c8edafc452d804f8990e8ef89c4f53e53bffdb0d) Merge main through 81829de and verify hot rotor material sensitivity and shroud event windows
- [3ad55dd](https://github.com/tianshao1992/nhp/commit/3ad55dd6856be49434a22d0f71499ed02374148c) Merge main through 2b482e5 and check dovetail reopening paths and Ritz correction

## 2026-12-29 · 失谐叶冠的逐根判稳与热态材料方向

**影响** 接触分段追踪在擦边处拆段。打靶允许固定永久粘着记忆并保留相应的中性乘子，独立时域回放在统一激振相位上比较解支。Rotor 67 加入材料扰动后静力重平衡、单片导数卷积和固定阶数的降阶基修正。双燕尾新增单侧就位路径、模态校正以及全载荷复核。TD‑45 读取兼容包内两种路径分隔符。

**复核** 主线记录的复核范围如下。 `tests.test_contact_window_rotor`、`tests.test_material_tangent`、`tests.test_botto_ritz` 与 TD‑45 读入相关测试通过。八叶盘 3228 Hz 的 27 个初值分别在三档模态数复核，较高两档另做每周期 32768 步的逐根配对。双燕尾 278 个接触集合与直接模态解比较。Rotor 67 五个频点以整环平衡检验同阶换基，两种刚度定义各筛选 209 对换位。全阶动力验证限于指定频点，公开网格和附加散差不代表在役试验。

- [81829de](https://github.com/tianshao1992/nhp/commit/81829dedc511efe3581fb0a6f9eea17a4bfbb981) Rebalance hot Rotor 67 blade materials and enrich wave bases at fixed rank
- [84785e2](https://github.com/tianshao1992/nhp/commit/84785e2eb6326a54bcbd2f1bbd8cef665d8a64f9) Resolve short shroud openings and verify 27 phase-aligned orbits with stick memory
- [2b482e5](https://github.com/tianshao1992/nhp/commit/2b482e5082aa33796ff44c0d8c457d19a5e69736) Track seating changes and correct dovetail modes against all 278 active sets
- [55c62b8](https://github.com/tianshao1992/nhp/commit/55c62b8df4c35e1db84aac3de50de679f13cfa3e) Read TD-45 ZIP members consistently on Linux and Windows and reject ambiguous matches
- [4cdc166](https://github.com/tianshao1992/nhp/commit/4cdc16604cdff26234c6a51d56ac6bc117c27ad3) Redistribute unilateral seating forces with a reusable dovetail contact compliance
- [9140e46](https://github.com/tianshao1992/nhp/commit/9140e468f1f5ec15d3241b082dd9c338219d3d72) Resolve paired grazing folds and multiple periodic branches on the mistuned shroud ring

## 2026-12-29 · 弱散热下的分层净热量与均温

**影响** [分层稀疏求解](docs/reuse_and_checks.md)中，常量模态的误差会被很弱的截面散热放大。`solve_layers` 对正负热源并存的列先精确累加整数或用 `math.fsum` 补偿浮点消去，再归一化。保留真实的微小净输入。接口、其他频阶和求解后端选择不变。

**复核** 运行 `python -m unittest tests.test_layers tests.test_pardiso tests.test_cudss_sequence tests.test_sequence_benchmark tests.test_residual`。本机首轮 54 项通过、3 项 CUDA 跳过，另在 CUDA 上通过分层与锁相两项检查。A40 与 RTX 3090 各通过含 TD-45、接触和分层求解的 70 项专项。七层非镜像平衡例中，全场最大绝对误差由 1.40 × 10⁻⁴ 降至 4.45 × 10⁻¹⁶ 以内。638,728 阶单线程 PARDISO 对照未观察到稳定提速。

- [e88613d](https://github.com/tianshao1992/nhp/commit/e88613dcd43c22e436b4977157227676221ae3dc) Recover mixed-sign net heat before solving the constant layer mode

## 2026-12-29 · 叶冠周期解与双燕尾单边接触

**影响** 合入[叶冠折点与闭合支](docs/shroud_loops.md)、[双燕尾摩擦](research/mistuning/botto_friction.md)和[静态接触重分配](research/mistuning/botto_static.md)。合并后按两侧章节表重建离线合集。试件的面形与静力假设仍需独立验证。

**复核** 配置公共 H8 网格、scikit-fem 和原始双燕尾输入。先运行 `python -m unittest tests.test_botto_friction tests.test_botto tests.test_botto_fe` 共 17 项。再运行 `python -m unittest tests.test_section tests.test_contact_path tests.test_event_brackets tests.test_contact_return_rotor tests.test_contact_survey_rotor tests.test_mistuned_contact` 共 39 项。静力合入后运行 `python -m unittest tests.test_botto_static tests.test_botto_friction` 共 12 项。三批均通过，测试有重叠。对照了局部接触反力、分离边界和完整矩阵残差，未证明所有周期支均已找到。

- [93414dc](https://github.com/tianshao1992/nhp/commit/93414dcc9c6a3e027a1b1077a8f4f99fffdc6574) Merge main through 4cdc166 and verify unilateral dovetail seating and contact compliance
- [5822f7a](https://github.com/tianshao1992/nhp/commit/5822f7ade9faff6113a348a3c2215ad851a4fac9) Merge main through 9140e46 and replay mistuned contact folds and periodic branch controls
- [4e1dc8d](https://github.com/tianshao1992/nhp/commit/4e1dc8d7689354a3a9146bf99580b3a878a0479b) Merge main through 3a899db and verify the held-out dovetail friction controls

## 2026-12-29 · 基波锁相、TD-45 跨平台复算与主线对照

**影响** [移动网格](docs/distributed_balance.md)在相位微分前统一实系数精度，解析切线在整周闭合时直接使用法向弹簧的旋转不变性。试探点失锁时继续折半，初始点失锁仍报错。[TD-45](research/full_annulus/td45.md) 按完整相对路径读取两种分隔符并拒绝歧义。同步双燕尾输入、波带凝聚和叶片换位。

**复核** 两台 Linux 机器在原包上复现同样三项读取错误。修正后用单线程 PARDISO 及 `NHP_TD45_STEADY=1`、`NHP_TD45_SOLVER=pardiso` 运行 `python -m unittest tests.test_td45 tests.test_aero tests.test_pressure_map tests.test_rotor_steady`，本机 21 项通过。波带和行波灵敏度专项 16 项通过。运行 `python -m unittest tests.test_distributed_balance tests.test_warp_distributed`，原失败用例改后通过，扩展接触专项 72 项通过。另在一台 CUDA 服务器按提交 37d50c4 核对上述四个 TD-45 模块、两个分布接触模块和 tests.test_layers 共 67 项，确认 Warp 核函数实际执行。专项与整库分开记录。

- [37d50c4](https://github.com/tianshao1992/nhp/commit/37d50c4cd4bca2751948c949282fe39259fb0127) Protect phase-locked contact tangents and backtrack through undefined trial phases
- [16dca40](https://github.com/tianshao1992/nhp/commit/16dca4086d3e2bec1ba721034463bdad98ca3f72) Merge main through 2242f95 and verify condensed bands and mistuning sensitivities
- [da5b71b](https://github.com/tianshao1992/nhp/commit/da5b71b225f750944eeec0ba45604c3619788b94) Read TD-45 ZIP members consistently on Linux and Windows and reject ambiguous matches
- [d3a6e6e](https://github.com/tianshao1992/nhp/commit/d3a6e6ee7692eae0351d5eef3f53c30edfe28d03) Merge main through 96712de and verify measured dovetail decays and reduced models

## 2026-12-29 · 整盘换位的峰值预测与双燕尾跨载荷复核

**影响** 新增窄频带动态凝聚、逐叶峰值和频率导数。Rotor 67 在相同工作点对同一批偏差比较解析梯度、自动微分和重新寻峰。双燕尾试验从原始速度识别衰减，再按轴载分组留出，比较单滑块与并联微滑的频移和损耗。

**复核** 运行 `python -m unittest tests.test_condensed_band tests.test_wave_mistuning tests.test_botto tests.test_botto_fe tests.test_botto_friction` 涉及的测试及 `research.mistuning.peak_gradient` 和 `research.mistuning.botto_friction` 实例。627 组换位或部分换位用完整投影矩阵逐峰复查。局部梯度不能预测所有控制叶片更换，双燕尾仅对已发表刚度区间内的记录比较，不作整盘耗能标定。

- [cb4486a](https://github.com/tianshao1992/nhp/commit/cb4486a955af1a69f28e04f16d07eacf4d1106fd) Check analytical sliding harmonics against event projection and held-out dovetail loads
- [2242f95](https://github.com/tianshao1992/nhp/commit/2242f95f17680688392276d56efd52c5232d3d99) Condense off-resonant waves and check blade peak gradients against autograd and permutations
- [96712de](https://github.com/tianshao1992/nhp/commit/96712deef15d98b1bd5e9f1b9310e6b8644ffac1) Resolve 74 dovetail decay records and test closed-interface modal limits

## 2026-12-29 · 叶根绑定、叶冠台架和表面压力

**影响** 固定同一份 Rotor 67 原包，在热态工作点加入体插值、分块应力切线和面质心载荷。保留原总拉格朗日基线及独立的单叶气动对照。双侧叶冠台架用于验证谐波需求与载荷漂移。

**复核** 主线实跑 `research.mistuning.rotor_controls` 的逐项对照与 22 叶官方四图，默认面压模型调谐与失谐包络相对差约 1.01% 和 1.30%。`tests.test_ahmed` 含本地论文的五项核验通过。厂商三角形排序与旋转刚度扰动细节仍待确认，台架合力也不足以识别全部接触状态。合入后启用 TD-45 单扇区复算，单线程 PARDISO 下运行 `python -m unittest tests.test_rotor_mapping tests.test_spin_batch tests.test_rotor_steady tests.test_finite_spin`，20 项通过。

- [5a15e50](https://github.com/tianshao1992/nhp/commit/5a15e50bf77e498f7f9a34ee768823e0dc9b1f94) Merge main through bdf8600 and verify pressure mapping and rotating stiffness controls
- [bdf8600](https://github.com/tianshao1992/nhp/commit/bdf8600a091b1ddfcd10adb00982ed6bdeba6b17) Trace Rotor 67 response differences to surface pressure and nominal rotating stiffness
- [6394f85](https://github.com/tianshao1992/nhp/commit/6394f853d19cfc31cc4f66080098a759a32c0d43) Check bidirectional shroud loads and harmonic sufficiency on the dual-contact rig
- [975ebb5](https://github.com/tianshao1992/nhp/commit/975ebb5500d7eaad325de6e984c8e5371fb65548) Resolve EO2 prestress bias with solid interpolation and batched spatial tangents

## 2026-12-29 · 大预载下的反力增量、预应力模态与台架对照

**影响** [分布接触](docs/distributed_balance.md)在整周闭合时直接保留法向增量，先合并各点静载再叠加位移。显式指定差分回退且有偏置时，按有效预载分组，避免差分步被较大静载吞掉。同步 [TD-45 单扇区](research/mistuning/rotor_steady.md)、[双侧叶冠台架](research/mistuning/ahmed.md)和相关复核说明。刷新合集及低压汽轮机公式。

**复核** 三个原本失败的回归均已通过。先执行接触、切线、叶冠和 Warp 主机路径 66 项，补入差分回退后复测 `python -m unittest tests.test_distributed_balance tests.test_warp_distributed` 共 24 项。配置已校验的 TD-45 数据包、单线程 PARDISO、`NHP_TD45_STEADY=1` 和 `NHP_TD45_SOLVER=pardiso`，运行 `python -m unittest tests.test_spin_batch tests.test_rotor_steady tests.test_finite_spin` 共 14 项通过。使用已校验的论文及 pypdf 运行 `python -m unittest tests.test_ahmed` 共 5 项通过。单扇区的频率核验针对指定模型。图中提取的谐波不能代替独立整机实测。

- [7bccd61](https://github.com/tianshao1992/nhp/commit/7bccd61b7ba81ecc505ae6fa19f4a151f67d29dc) Merge main through 6394f85 and replay the bidirectional shroud signal checks
- [a1bd88e](https://github.com/tianshao1992/nhp/commit/a1bd88e0488f9c1c3dad0d8287e90982aa94f899) Merge main through 975ebb5 and verify the TD45 single-sector prestressed EO2 mode
- [8ecf6bb](https://github.com/tianshao1992/nhp/commit/8ecf6bbc751f5ea846f2af66f1a0213a64f3159a) Retain fully closed Jenkins increments and combine local preload before projection
- [ef2d0cd](https://github.com/tianshao1992/nhp/commit/ef2d0cd7ccc46e07e03dda8fbeaceb30b08d5e67) Merge main through 56cb4f5, refresh the layer guide and render turbine equations

## 2026-12-29 · 分层导热的镜像热源和常量模态

**影响** [层间耦合与温度误差](docs/reuse_and_checks.md)增加七层反例。截面与耦合沿轴向恒定，且热源逐节点严格对称或反对称时，三种后端只分解对应奇偶性的模态。反对称时跳过常量模态，避免变换舍入值除以微弱的横向散热。普通热源保留原路径。

**复核** 先用独立的三行矩阵复算反对称解，再运行 `python -m unittest tests.test_layers tests.test_cudss_sequence tests.test_sequence_benchmark tests.test_pardiso tests.test_residual`。本机 51 项通过，关闭 CUDA 时 3 项跳过。另在 79,841 阶截面组成的八层模型上逐次核验全场、测点、平衡和层间热流。近似镜像保留全部模态。精度仍受真实常量载荷与截面条件数限制。

- [c36ff09](https://github.com/tianshao1992/nhp/commit/c36ff099e4f0bf506eb741459cd6e3643eee53b1) Resolve only excited reflection modes in layered sparse heat solves

## 2026-12-29 · 气动反馈、失谐叶冠与涡轮实测

**影响** 增加热转子压力和复气动力对照，区分叶片刚度偏差与预压偏差。补入 SO-3 跨升降速、DGEN 380 低速测量和 380 MW 级末级叶片的跨背压对照。

**复核** 已实跑 TD45 两个工况各六个原方程检查点、八叶盘开离分支和三类公开测量。按 `research/mistuning/README.md` 复算。官方曲线用于数值对照，光强脉冲未标定为位移。升速校正不保证降速受益，物理接触参数仍需独立辨识。

- [7a8bf74](https://github.com/tianshao1992/nhp/commit/7a8bf74806e4bb2d875d01ec6164e9b91f9defac) Verify low speed turbofan probe alignment and steam turbine blade holdouts across back pressures
- [e7e06d9](https://github.com/tianshao1992/nhp/commit/e7e06d96419d12d9eee97ce4f588e5917e667fff) Check paired SO-3 peak trends and follow distinct shroud opening branches
- [63bfce7](https://github.com/tianshao1992/nhp/commit/63bfce79a6be9726f5269c57bd650e4afa2b675b) Verify rotating mistuned response with thermal prestress and non-Hermitian aerodynamic feedback

## 2026-12-29 · 扫频输入复用、风扇探头和背压留出试验

**影响** [分布平衡模型](docs/distributed_balance.md)构造时固定自由响应和接触面积，外部工作数组可继续用于其他频点。`eq.free` 和 `eq.area` 为只读数组，变更工况须重建模型。同步 [DGEN 380 光学探头](research/mistuning/dgen380.md)和[低压汽轮机](research/mistuning/lp380.md)的逐叶检验。

**复核** 先复现两点静态反例，再执行 `python -m unittest tests.test_distributed_balance tests.test_warp_distributed tests.test_jenkins_policy tests.test_jenkins_closure tests.test_shroud_peaks tests.test_shroud_pressure tests.test_shroud_work_sensitivity tests.test_warp_shroud_bench`，主机与 Warp CPU 共 54 项通过。另执行 `python -m unittest tests.test_lp380 tests.test_dgen380 tests.test_so3`，使用已有信号归档和论文图，13 项通过。光学重复特征与论文提取值不能代替独立实机的气动载荷验证。

- [a7fa0c1](https://github.com/tianshao1992/nhp/commit/a7fa0c1bdaa8770bef396717f7f42f294601a6ff) Merge main through 7a8bf74 and validate probe alignment and pressure holdouts
- [bb7f88c](https://github.com/tianshao1992/nhp/commit/bb7f88c22d9de45ba38d1430d2c77247f9924e9d) Keep distributed balance loads and areas stable across reused frequency buffers

## 2026-12-29 · 分布接触的三机配对计时

**影响** [分布接触与伴随](docs/distributed_balance.md)增加三台机器的同机配对和可运行的梯度示例，分别报告只构造线性化、再取四个显式列和再算逐点梯度的代价。对照固定版本 `db64d70` 与 `2c94fe8`。

**复核** 三机各测两种规模、两条后端路径和三种工作量，每组预热一对、正式十对。核对输入分量、平衡残差、开离与滑移点数、梯度和 60 个表中数值。本机运行 128 点、384 点及原有伴随示例。计时不包括有限元分解、求参考伴随或完整 Newton 迭代。

- [aaeb95a](https://github.com/tianshao1992/nhp/commit/aaeb95a55d199f100358222f319b9ffc44e08d5f) Compare distributed linearization and gradient workloads on three machines

## 2026-12-29 · SO-3 叶尖定时与叶冠开离解支

**影响** 合入[低速叶尖定时和高速峰值](research/mistuning/so3.md)、[叶冠开离与解支](research/mistuning/contact_survey.md)。两组 SO-3 工况的观测方式不同，不能跨试验按叶片编号配对。

**复核** 执行 `python -m unittest tests.test_contact_survey_rotor tests.test_so3 tests.test_mistuned_contact`，20 项通过。使用核验过的本地低速测量、论文矢量图和 H8 网格，未重做全部参数扫描。高速峰值来自图中标签，未取得该试验的原始时序。

- [9cf3f67](https://github.com/tianshao1992/nhp/commit/9cf3f679e3f9365be15ed47b47801dbbd891971d) Merge main through e7e06d9 and verify SO-3 blade data and shroud branches

## 2026-12-29 · 离心与热预载下的叶盘气动反馈

**影响** 同步[旋转预应力、非厄米反馈与参考图核验](docs/rotor_aerodynamics.md)。图区间最大响应和固定频率下的幅值偏差需分开报告。重新生成包含分布接触与旋转叶盘两章的离线合集。

**复核** 本机执行 `python -m unittest tests.test_finite_spin tests.test_rotor_reference tests.test_wave_feedback tests.test_wave_mistuning tests.test_pressure_map tests.test_aero`，31 项通过。覆盖合成 H20 刚度、初应力、行波方向、显式整环残差、图像坐标和本地 TD-45 输入。未重新下载厂商图或求解全套流固耦合问题。

- [501e886](https://github.com/tianshao1992/nhp/commit/501e886251192a9b2360a767081a0475c08e8c99) Merge main through 63bfce7 and check spin, pressure and aerodynamic feedback

## 2026-12-29 · 接触导数的柔度快照

**影响** [分布接触平衡](docs/distributed_balance.md)的 `JenkinsBalance.g` 改为只读属性。已有可写视图能改写标为只读的原数组，使主机切线、设备副本和延迟参数列不一致。构造模型时固定缓冲区，跨模式可传入 `eq.g` 复用。改变柔度需重新构造模型。

**复核** 修复前新增两项回归均失败。修复后在 CPU 和 Warp 的 CPU 设备上运行 `python -m unittest tests.test_distributed_balance tests.test_warp_distributed tests.test_shroud_peaks`，29 项通过。核对单点闭合解的残差、正反向切线、两次读列和三点混合状态，并运行文档中的伴随示例。

- [64b73f8](https://github.com/tianshao1992/nhp/commit/64b73f8c2b9816a24c9cb3b20ded65004cb7be1c) Freeze distributed receptance across cached columns and Warp tangent products

## 2026-12-29 · 气动激励方向与行波

**影响** 合入[外部压力映射](research/mistuning/pressure.md)和[叶片气动系数](research/mistuning/aero.md)，区分外部激励、行波阶次和运动相关的气动力。厂商全环显式相位对应本库阶次 −2，旧的 +2 作为独立对照保留。

**复核** 本机执行 `python -m unittest tests.test_aero tests.test_pressure_map tests.test_wave_mistuning`，18 项通过。使用已有 TD-45 数据核对表面方向、复力投影和单叶悬臂响应，未重算流场。主线记录气动系数与图 45.21 仍有约 4.22% 的差异。其首轮本机回归的 1,027 项包含当时尚未提交的局部试验，不能当成固定快照的验收结果。

- [169d250](https://github.com/tianshao1992/nhp/commit/169d250499fa5cd9f617d737486ecfe60a4d7c25) Merge main through 20070c9 and verify pressure mapping and wave orientation
- [20070c9](https://github.com/tianshao1992/nhp/commit/20070c9553a399241b57412d03b7b622eb81024a) Separate external pressure mapping, travelling wave orientation and blade aerodynamic feedback

## 2026-12-29 · 叶身刚度和接头预压的共同失谐

**影响** 将[八叶盘接触算例](research/mistuning/contact.md)合入研发分支。逐叶改变刚度时重新装配整环，结合接头张开时长与功率平衡核对非线性响应。

**复核** 本机执行 `python -m unittest tests.test_mistuned_contact tests.test_shroud_mistuning`，10 项通过。给定散差的数值算例中，预压分布的相对位置影响开离。材料与预压散差为指定值，未作实测识别。

- [3591180](https://github.com/tianshao1992/nhp/commit/3591180ae5f9687f43489bac5fddc4e2cf331ad3) Merge main through 630fac1 with combined material and preload mistuning verification
- [630fac1](https://github.com/tianshao1992/nhp/commit/630fac187d69efa2206110a7d8cbbd18ab23240b) Verify joint opening and energy balance with simultaneous blade and preload mistuning

## 2026-12-29 · TD-13 曲边四面体与汽轮机激振交点

**影响** 同步[曲边 T10 积分](research/mistuning/t10.md)、[叶轮独立网格](research/mistuning/impeller.md)和[Campbell 图表复算](research/mistuning/campbell.md)。保留扇区与整环各自的网格、单位和测点定义。

**复核** 本机执行 `python -m unittest tests.test_campbell tests.test_impeller tests.test_t10`，17 项通过。使用缓存的表格和网格，核对压力合力、节点匹配、积分和交点，未执行外部求解器或重做整环非线性响应。

- [f455bbe](https://github.com/tianshao1992/nhp/commit/f455bbea3bdc84099fd4ffd9f542aaa94770c629) Merge main through f76f418 and verify the TD-13 and Campbell checks
- [f76f418](https://github.com/tianshao1992/nhp/commit/f76f418fb5255a1953ab8dc6f198c0a3abb73659) Audit TD-13 curved elements and recover steam blade Campbell intersections

## 2026-12-29 · 二十节点单元的材料参数与装配复核

**影响** 同步[二十叶整体叶盘](research/mistuning/blisk20.md)的预应力计算与材料接口。单独检出 `9142bdb` 时，H20 装配尚不接受材料关键字，需一并采用 `b1ce31f` 中的装配实现。

**复核** 在同步分支先复现六面体与退化楔体的两处 `TypeError`。合入配套实现后执行 `python -m unittest tests.test_steam tests.test_blisk20 tests.test_wave_mistuning tests.test_research_fem`，24 项通过。包含缓存图表和单元合成载荷检查，未重算全叶盘的试验工况。

- [76fec56](https://github.com/tianshao1992/nhp/commit/76fec5661efb0559a81e905c2a7a1f6d875a96e9) Merge main through b1ce31f with matched H20 material parameters and blade mistuning

## 2026-12-29 · 逐叶刚度失谐、快速扫频和实测叶片对照

**影响** 增加[整环失谐求解与复核](docs/blade_mistuning.md)和[叶片数据入口](research/mistuning/README.md)。实对称周期结构可复用反向行波，逐叶改变刚度时保留各空间阶次的相互作用。TD-45 用静止结构与规定压力做数值试验。测量数据只在本地读取。

**复核** `python -m unittest tests.test_wave_mistuning tests.test_td45 tests.test_research_fem` 的 14 项通过。`python -m research.mistuning.verify --solver pardiso` 的 9 个全阶校正点通过，另有一项关闭校正后超出预算。复算了 20 叶离心刚化、13 叶手锤记录、径流涡轮的留出速度谱及汽轮机图表。13 叶高两阶的重放仍有偏差，汽轮机试验编号仍需原始记录澄清。

- [b1ce31f](https://github.com/tianshao1992/nhp/commit/b1ce31f905817439aba6957cd1af95f69b7ff21e) Couple mistuned blade stiffness across waves and verify fast Rotor 67 sweeps in physical coordinates
- [9142bdb](https://github.com/tianshao1992/nhp/commit/9142bdbfceb6c95225c402c9e7704849b82170f3) Check centrifugal stiffening against code_aster and audit steam shroud measurements
- [bbd4a23](https://github.com/tianshao1992/nhp/commit/bbd4a234f79bba9a9f1c9ed4541711bd3174c05d) Cross-validate measured radial turbine mobility on held-out impacts
- [19e4999](https://github.com/tianshao1992/nhp/commit/19e4999844f0dfa29574a40d0613609bdf7934ab) Verify measured rotor scatter and replay thirteen manual impact tests
- [b8a4885](https://github.com/tianshao1992/nhp/commit/b8a4885be4beb572ea322b21a6d73e6a277c3b10) Reuse reciprocal wave transfers and static blocks in mistuned shroud solves

## 2026-12-29 · 叶冠伴随的按需参数列与失谐实测核验

**影响** 分布接触的 `lin.partials` 首次读取时才传递各参数列。CPU 与 Warp 共享只读柔度时可复用存储，可写输入会在模型构造时复制。[峰值求导](docs/distributed_balance.md)复用一次反力伴随，单列处理频率。并入[十三叶轮盘](research/mistuning/wheel.md)与[径流涡轮](research/mistuning/radial.md)的试验数据核验。原始输入独立缓存。

**复核** 本机运行分布平衡、叶冠峰值、连续变分与设备投影等 38 项，另运行 `python -m unittest tests.test_wheel tests.test_radial` 共 9 项，含缓存实测。三阶制造解在 128 和 384 点各交替测十对，384 点只线性化时两个后端均改善，取全部列时四分位区间重叠。不能据此推算整场求解时间。

- [210db50](https://github.com/tianshao1992/nhp/commit/210db50f6ce5d5a5b30f9d2bd54e36874f4f6cd1) Merge main through bbd4a23 with wheel and radial turbine measurement checks
- [2c94fe8](https://github.com/tianshao1992/nhp/commit/2c94fe806d97fe6a9e2f2904f55cdb4716aadf64) Defer distributed parameter transfers and reuse one reaction dual for contact sensitivities

## 2026-12-29 · 逐点预载、设备轨道与互易波传递

**影响** 合并主线分布接触与 Warp 求解。[逐点预载](docs/warp_distributed.md)进入法向直流，回传增量力时扣除静态参考。带切线的求解保留同一次投影的轨道和开离状态。并入[失谐柔度](docs/mistuning_transfer.md)的互易关系和静态块复用。

**复核** 本机 `python -m unittest discover -s tests -p "test_*distributed*.py"` 通过 21 项，含两点开离反例、移动相位和伴随。失谐叶盘专项 5 项通过，检验阻尼波的普通转置及驱动与观测端口顺序。Warp 路径限采样返回映射。

- [db64d70](https://github.com/tianshao1992/nhp/commit/db64d70b2becd050902259f7a441a621d1a75980) Merge main through b8a4885 and rebuild the integrated methods guide
- [d44e612](https://github.com/tianshao1992/nhp/commit/d44e612b81589f9ec7fe5eaa80516eb9d73b6b2b) Merge main through 81e81ac and retain point preload, orbit and adjoint in Warp solves

## 2026-12-28 · 割线探点的频率权重与分块求解计数

**影响** `FrequencySweep(secant=True)` 限制频率权重对探点校正半径的贡献，合并末段短步，不放宽精度或尝试次数。无效权重即使在探点结束也会被拒绝。`Batch-*` 发生短基回退时，`steps` 按已完成的回代统计，当前场实际采用的维数另见 `field_dimension`。见[割线探点与解支校验](docs/algorithms.md)和[计数反例](research/sparse_solvers/README.md)。

**复核** 本机运行扫频、工作流、配点和网页日志测试共 37 项，稀疏专项 67 项。频率权重 0.001、1 和 1000 分别验证同一组 274 条单谐波路径，原权重 1000 的 16 次错支消除，三组均在默认十次内通过。另有 480 条留出检查和 20 条轨迹对照通过。回代反例实做两次，旧表只记一次，修复后仍保留测点失败。

- [8d29ea9](https://github.com/tianshao1992/nhp/commit/8d29ea9c624a9632dd2c7dd0e4196f3c5e43a21f) Explain frequency weight limits and actual work after a prefix fallback
- [fbbbd3e](https://github.com/tianshao1992/nhp/commit/fbbbd3eef2d3a90170dc385ab3d9b03fb01e20ab) Count all anchor backsolves when a gyro block falls back to a shorter prefix
- [8bc1729](https://github.com/tianshao1992/nhp/commit/8bc1729fc320a2f9ef1107c31412ed838bb5a5cb) Bound secant probe corrections under frequency rescaling and avoid tiny terminal steps

## 2026-12-28 · 实矩阵复移位的 CUDA 补偿复核与分块扫频

**影响** `ShiftedKrylov(..., cuda_replay=True)` 可将有相消风险的实矩阵复移位筛查交给 CUDA，默认关闭。临界值和异常量级转回主机完整求和，校正仍在主机。`gyro` 的 `Batch-*` 方法采用静刚度实基和块内重新投影。`--block` 选择块宽，`--cuda-replay` 启用设备筛查，CSV 增加实际位移维数、复核和回退次数。组首计入共享工作，按整段比较。见[误差余量和三机对照](docs/reuse_and_checks.md)。

**复核** `0a4f944` 的三个主机各通过 64 个专项。两后端、三次序、两种投影与两种筛查共 2,880 个正式点，96 个未重新投影的首遍 1800 Hz 检测向量超差。开启重新投影时 1,440 个正式点全通过。切换筛查未改变验收状态。独立 cuDSS 分解位移有微小差异，另在本机固定回代结果复查 30 对均相同。`113360a` 的分块命令在本机运行，专项增至 66 项。运行 `python -m unittest tests.test_cuda_replay tests.test_gyro_response` 检查消去、边界回退和弱测点。

- [ce8766d](https://github.com/tianshao1992/nhp/commit/ce8766df0827f49af428098a23c6cf665622140c) Document CUDA replay safeguards and three-host gyro block comparisons
- [113360a](https://github.com/tianshao1992/nhp/commit/113360ae7132af2faf1d7d69fc1c20e8a2e5cc13) Benchmark block reprojection and report actual CUDA checks per gyro frequency
- [0a4f944](https://github.com/tianshao1992/nhp/commit/0a4f9448ed7e1fa7592e6117a1b6d4504d4b4785) Screen shifted equilibrium on CUDA with compensated products and host fallback

## 2026-12-28 · 同一批次内共用后续频点的投影空间

**影响** `ShiftedKrylov.solve_many(..., enrich=True)` 在重建全场前用同一块内已增长的基重算较早移位的小型投影。原方程超差时再检查原短基，默认关闭。额外投影不需要锚点回代，仍须独立核验检测输出。见[两自由度反例与频率顺序对照](docs/reuse_and_checks.md)。

**复核** 本机运行移位、残差、陀螺仪、复用及工业专项 54 项。覆盖块宽为一、实基和复基、重复频率及近似逆导致大基超差的回退。真实陀螺仪在两个后端和三种次序下首轮从 26/30 增至 30/30，每次仍用十次静刚度回代。三机方法计时另用 `7624fb3`，只比较逐点求解。

- [d41d4a0](https://github.com/tianshao1992/nhp/commit/d41d4a0729b0f1199f30a91e255ff53cc6b0ac36) Describe optional block reprojection and compare static gyro factors across hosts
- [d5b7e87](https://github.com/tianshao1992/nhp/commit/d5b7e8766fb909b4a7852008a66e86ff2c6aa2aa) Reproject early shifts in the shared block basis with a checked prefix fallback

## 2026-12-28 · 陀螺仪的实锚点扫频和弱测点验收

**影响** [陀螺仪频响](research/sparse_solvers/gyro.py)新增 `Static-SuperLU`、`Static-PARDISO-1`、`Static-PARDISO-8` 和 `Static-cuDSS`。每轮只分解一次实静刚度，逐频扩展共用实基。`gyro.csv` 的 `passed` 现要求求解器状态正常、原方程力平衡达标，且全场和检测向量相对差均不超过 `--response-rtol`，默认 1e-7。`balance_passed` 与 `response_passed` 分列保留。旧表须先统一判据。详见[弱测点反例](docs/reuse_and_checks.md)。

**复核** 本机专项 49 项通过。独立双振子反例在弱载荷下力残差小于 1e-9，检测向量误差却超过 99%，新判据识别出超差。真实陀螺仪每种方法五频，预热一次、正式一次。力容差 1e-8 时，四种方法在 1800 Hz 均因检测向量超差被拒绝。改为 3e-9 后，正式 20 点通过。仅用于数值核验。

- [c8a0ce0](https://github.com/tianshao1992/nhp/commit/c8a0ce00934b3c381873834070466b783410a45f) Explain static factor reuse and independent gyro detector acceptance
- [be4dfc7](https://github.com/tianshao1992/nhp/commit/be4dfc7752587a1e23f265988e12271f6e0bedf7) Benchmark a single real static factor across complex gyro frequencies
- [31ec0e2](https://github.com/tianshao1992/nhp/commit/31ec0e23fff5cd578effce4b45a3db6013c20189) Require solver success and detector accuracy in gyro benchmark acceptance

## 2026-12-28 · 复移位原方程核验的高低位乘积复用

**影响** 同一批 CSR 行内复用重复因子的高低位。低于半个网格间距时直接把该项累加到尾和，保留原累加顺序与临界回退。没有跨批缓存，未更改求解容差或公开接口。见[五频复核的三机计时](docs/reuse_and_checks.md)。

**复核** 在提交 `c2f63a9` 上三台主机各通过 91 项，覆盖复移位、稀疏残差、cuDSS、扫频、配点和限位等。单线程 PARDISO 复锚的陀螺仪五频实测，每台主机与 `354d87c` 逐次核对位移与补偿残差向量摘要，预热一轮后交替六轮。该 CPU 算例的全程中位耗时分别降低约 8.5%、10.9% 和 13.4%。本机另以有理数验收 100 条小型算例，判定均一致。

- [c280dea](https://github.com/tianshao1992/nhp/commit/c280dea8c9de3f3b99fd1bffdbdc2800ab7477d8) Report three-host costs of the compensated frequency checks
- [c2f63a9](https://github.com/tianshao1992/nhp/commit/c2f63a95bca5442bba9f24aface161125d9c6060) Share local product splits and skip zero heads during compensated CSR checks

## 2026-12-28 · 割线扫频的局部预测与探点细分

**影响** `FrequencySweep(..., secant=True)` 从校正后的起点沿频率切线预测第二个解。Newton 失败或加权校正距离超过预测步长时减半重试。内部细分点只参与定向，曲线仍保存指定的探点。探点阶段也受 max_step 约束。失败时保留起点与对应的时域缓存。见[探点与折点复核](docs/algorithms.md)。

**复核** 本机运行扫频、限位、分析、共振和算例稳健性专项 33 项。两种导数的 20 个探点工况联合验收从 6 项通过增至全部通过。单谐波三解区另取 270 个有序探点，默认预算下同支 268 个，明确失败 2 个，预算调至 16 次后全部同支。七阶稳定高支仅在共有频率对照独立时域积分。未验证任意强弯曲解支的唯一性。

- [4df90e1](https://github.com/tianshao1992/nhp/commit/4df90e12f975548af3854dbc30b218d13b1aef5a) Explain weighted secant probes and quantify branch selection near folds
- [7af80f3](https://github.com/tianshao1992/nhp/commit/7af80f35514d02ecb8d2dc5b48339705443ea99d) Predict secant probes along the frequency tangent and subdivide distant corrections

## 2026-12-28 · 扫频、扫参与已保存曲线的截面校正

**影响** 终点被严格夹住时，先在两端解的全部系数上插值。校正距离超过一整段弦长时，从参数更近的端点重试一次。两次校正均失败时保留失败诊断。已保存曲线的横截查询采用相同检查。距离只是局部筛查条件，不能保证穿过折返后解支唯一。见[同频多解对照](docs/reuse_and_checks.md)。

**复核** 本机专项通过 35 项。对照 Duffing 降频低支、升频中支与刚度扫参，在一至七阶奇数截断下分别采用解析导数和自动微分，粗步与细步的全系数及力平衡联合验收从 6/24 增至 24/24。另用单谐波幅相方程核验多根，仅对七阶降频低支做独立时域对照。高刚度限位算例也复核了端点残差。

- [3054e0e](https://github.com/tianshao1992/nhp/commit/3054e0e2e1ddeab4c38c186b8dc7283d675f7245) Explain branch checks for coarse sweep endpoints and transverse sections
- [17aa750](https://github.com/tianshao1992/nhp/commit/17aa75052af3fcd10fb9f03a88326b69d88cb6d6) Guard continuation endpoints and saved crossings against converged distant roots

## 2026-12-28 · 实数锚点和复频率扫频

**影响** `ShiftedKrylov(..., real_basis=True)` 允许直接传入实数回代。仅当两矩阵、锚点和载荷为实且逆算子返回实数组时适用。两组大基容量减半，目标移位和响应仍可为复数，默认行为不变。参见[静刚度与通道误差对照](docs/reuse_and_checks.md)。

**复核** 本机运行 `tests.test_shifted`、`tests.test_gyro_response`、`tests.test_reuse_benchmark`、`tests.test_residual` 和 `tests.test_industrial` 共 46 项。对照 50,000 阶三对角链与真实陀螺仪。后者在静刚度锚点的首频曾满足力残差却未满足测点精度。仅为该实验收紧容差后，PARDISO 和 cuDSS 的五频结果均达标。重复运行时通道误差末位有差异，仍须独立验收。

- [25df375](https://github.com/tianshao1992/nhp/commit/25df375e4787b74b43aaacf859d9a3a852b43246) Explain static real anchor reuse and verify detector accuracy separately from force balance
- [8c3fc6a](https://github.com/tianshao1992/nhp/commit/8c3fc6a0115b77859570a8d9b717526723c2690e) Allow a real Arnoldi basis and real sparse factors for complex target shifts

## 2026-12-28 · 复移位扫频的误判与补偿核验成本

**影响** `ShiftedKrylov.solve` 和 `solve_many` 共用原始复矩阵的补偿回代。先估计各自由度上的力，再对可能改变判定的列分块求和。基用尽后，允许利用已有投影最多修正两次。构造时设 `refine_steps=0` 可关闭修正，返回值的 `refinements` 记录实际接受次数。参见[轻阻尼振子和陀螺仪复算](docs/reuse_and_checks.md)。

**复核** 运行 `tests.test_shifted`、`tests.test_gyro_response`、`tests.test_reuse_benchmark`、`tests.test_industrial`、`tests.test_residual` 和 `tests.test_cudss_sequence`，三台主机同一提交 `755bd46` 各通过 51 项。对照共振、刚性支座、奇异点、重复下标、空行及临界残差。用真实结构五个频点复查完整方程、位移和十二个检测通道。分块核验配对只比较相同补偿策略的实现成本。

- [7215bbc](https://github.com/tianshao1992/nhp/commit/7215bbcd1b992e52f80c388d5c530bda604c43cd) Document resonance checks and the cost of verifying a real gyroscope sweep
- [755bd46](https://github.com/tianshao1992/nhp/commit/755bd460149e92b1497901c8dc8592aa671b4b54) Accelerate sparse pencil checks with segmented exact leading sums and a full fallback
- [2b3c178](https://github.com/tianshao1992/nhp/commit/2b3c17887fafb819d0b5847483d47a40b712894f) Screen shifted residual roundoff with actual displacements at stiff supports
- [aa96fb6](https://github.com/tianshao1992/nhp/commit/aa96fb63134a41444d87836e2669d13a6ceff31c) Refine rejected resonant shifts in the existing Arnoldi space with independent acceptance
- [f277daa](https://github.com/tianshao1992/nhp/commit/f277daa1c6e408b1c76a474abd7ae4eb63f45039) Recheck cancellation-sensitive Krylov shifts against the original complex pencil

## 2026-12-28 · 定频配点兼容和延拓探点的解支归属

**影响** 恢复 `TimeCollocation` 的定频平衡调用，仅在追峰预校正需要时传入参数覆盖。`FrequencySweep` 和 `ParameterSweep` 的探点统一从已校正起点出发，降低独立线性初值导致的跳支风险。过大探测间隔仍需独立检查。

**复核** 首次整库发现三项配点错误，修复后在三台主机完成同一提交 `6cb276b` 的 891 项回归。运行 `tests.test_collocation`、`tests.test_sweep` 和 `tests.test_workflow`，核对单谐波解析根、七阶升频及独立时域复算。见[探点换支对照](docs/algorithms.md)。

- [3d0718e](https://github.com/tianshao1992/nhp/commit/3d0718e34864284e20a8029a0a36fa043bfbfb79) Document how corrected probes preserve the driven Duffing branch
- [6cb276b](https://github.com/tianshao1992/nhp/commit/6cb276b42de4431b2c7bc7d5f97e584dcbe9fdc1) Start frequency and parameter probes from the corrected branch state
- [4d81540](https://github.com/tianshao1992/nhp/commit/4d815408031524a89de4f96958843083ce4ed465) Keep fixed-frequency Newton compatible with time collocation during peak bootstrap

## 2026-12-28 · 摩擦分离的时域多解和刚度稳定边界

**影响** 在三自由度双斑块算例上增加[摩擦射击](docs/friction_shooting.md)、[冲量补偿差分](docs/friction_replay.md)和[局部幅值延拓](docs/friction_boundary.md)。按闭合相位与状态识别重复轨道，保留未通过的初值。仅接受第二斑块全开、第一斑块每段先粘后滑直到分离的事件序列。

**复核** 运行 `python -m unittest tests.test_friction_boundary tests.test_friction_shooting tests.test_friction_replay`，15 项通过。多阶初值和加密对照在 10000 N/μm 确认至少三条周期解。两条每周期四次闭合的响应通过同一刚度折点相连。131072 步差分在四个对照点分类一致，谱半径误差未单调下降。

- [7edf48c](https://github.com/tianshao1992/nhp/commit/7edf48cc20d114037952e082d917e28f8435e27f) Connect two four-contact orbits through an amplitude cut and verify fold and flip boundaries
- [2f285c5](https://github.com/tianshao1992/nhp/commit/2f285c5696a8c0151f5ea86c544488bd7b5ad1dc) Recover distinct intermittent friction orbits with event shooting and check slip work against independent replay

## 2026-12-28 · 分层导热的系数求和与 SuperLU 排序

**影响** 派生钢轨直接对截面刚度存储值求和，显式检查正耦合，分离指数避免中间缩放溢出。`solve_layers` 新增可选 `superlu_order`。默认 `MMD_AT_PLUS_A`，显式指定时不能同时选 PARDISO 或 CUDA。

**复核** 实跑 `tests.test_layers`、`tests.test_industrial`、`tests.test_reuse_benchmark`、`tests.test_sequence_benchmark` 共 33 项。对照近消去矩阵、质量单位变化及 79,841 自由度截面的两层模型，用全矩阵残差、六个测点和全场核对两种排序。见[复算与单次计时边界](docs/reuse_and_checks.md)。

- [99e8dde](https://github.com/tianshao1992/nhp/commit/99e8dde5f8f163d33ef7c66cbe4d1e7d709c257b) Document rail heat loss cancellation and reproducible SuperLU ordering checks
- [201b450](https://github.com/tianshao1992/nhp/commit/201b450cad86171f93b1e98c2daffb96ff4bbe29) Allow explicit SuperLU ordering for coupled and independent layer solves
- [eb37281](https://github.com/tianshao1992/nhp/commit/eb37281c4249577a55e9b692f06c2ec234672a63) Preserve layer coupling under stiffness cancellation and extreme mass units

## 2026-12-28 · 刚度折返、分离端反力与多周期打靶

**影响** [刚度追踪](docs/shroud_stiffness.md)在已分辨的折点两侧分别求截面交点。[混合反力](docs/mixed_reaction.md)同步校正反力增量，避免大刚度放大位移舍入误差。增加无摩擦 [T](docs/normal_shooting.md)、[2T](docs/period_doubling.md) 与 [4T](docs/period_four.md) 的独立时间积分和谐波阶次复核。

**复核** 运行 `tests.test_section`、`tests.test_normal_shooting`、`tests.test_period_doubling`、`tests.test_period_four` 和 `tests.test_shroud_stiffness`。四周期算例 11.75 N/μm 的 H28 漏掉开闭切换而误判稳定，H252 与时域均判为不稳定。固定阶次的极大刚度平衡不保证时间波形可信。

- [2b90e77](https://github.com/tianshao1992/nhp/commit/2b90e774f3a65b73010efdf59cce039ee2273043) Trace four-period contact orbits from both ends and test missed instability from truncated switching times
- [243a74c](https://github.com/tianshao1992/nhp/commit/243a74c2c5c2dfd015ff45d4c586c70228a6461d) Recover paired cuts at folds and verify two-period contact branches by shooting and half-frequency balance
- [527e417](https://github.com/tianshao1992/nhp/commit/527e41712fdf405aa54ddbecf773844b1eb01e54) Recover very late slip without masking shear at lift-off and check mixed reactions through extreme stiffness
- [d63a741](https://github.com/tianshao1992/nhp/commit/d63a741e2990b00116716543fdf08edd340baf30) Verify normal-contact turns by shooting and retain consistent reaction increments at extreme stiffness

## 2026-12-28 · 共振峰的单位换算、零种子和弱三阶响应

**影响** 固定参数追峰和弧长延拓用目标谐波的幅值平方验收驻点，最终候选变小时收紧尺度。目标直接受迫时单独检查其力平衡。线性初值缺少目标谐波时先按请求参数定频校正，无可用幅值则报告 `SolverError`。普通定频调用不变。

**复核** 本机运行 `tests.test_peak_scaling`、`tests.test_resonance`、`tests.test_workflow` 等 81 项和[算法说明](docs/algorithms.md)中七段示例。用解析峰、单谐波 Duffing 公式、三次卷积和独立时域灵敏度核对两种求导与三档截断。时域对照仅覆盖从静止可达的局部周期支。

- [5df513f](https://github.com/tianshao1992/nhp/commit/5df513fd263d4296b3b84be3143b21b2cdb79e58) Explain dimensionally consistent peak checks and independent Duffing time integration
- [0312c9d](https://github.com/tianshao1992/nhp/commit/0312c9deb26b980ebcf0f337eecd84fa12a65166) Scale peak balance and stationarity by the observed harmonic across continuation steps

## 2026-12-28 · 实正定序列的 GPU 分解与分层导热

**影响** 新增 `nhp.fem.cudss_sequence` 与 `solve_layers(..., cuda=True)`。同模式实正定 CSR 复用 cuDSS 分析，系数变化后重新做数值分解。与 PARDISO 路径互斥。`layered` 的热平衡改用载荷绝对值之和归一化。见[复算与适用边界](docs/reuse_and_checks.md)。

**复核** 实跑 `tests.test_cudss_sequence`、`tests.test_layers`、`tests.test_sequence_benchmark` 等 60 项专项，在三台主机逐列核对三对角、NASA 4704 和 Rail 79,841，并校验八层模型的全矩阵回代和测点。序列使用单线程 CPU 基准和单卡独立复测，跨平台末位差单列。此批未重跑整库。

- [66b80c0](https://github.com/tianshao1992/nhp/commit/66b80c002e9717621a1e26d05fd2e2e692d2c2f0) Document same-pattern GPU solves and verified layered heat balance
- [34a1e71](https://github.com/tianshao1992/nhp/commit/34a1e711a1d8778cb7af5ba657d853ca1fc9e619) Pair cuDSS and PARDISO analysis reuse with independent industrial matrix checks
- [28ac811](https://github.com/tianshao1992/nhp/commit/28ac81101a372005c9b561689639bd1a01baab86) Compare GPU direct section solves on the layered rail and handle zero net heat
- [9f9b994](https://github.com/tianshao1992/nhp/commit/9f9b9948580ef3a18e3190446fef4660986cf538) Offer cuDSS for layered SPD sections and reuse one analysis across cosine modes
- [4e3d786](https://github.com/tianshao1992/nhp/commit/4e3d786e3e485d036899ce9de99d6a203e2ebc45) Reuse cuDSS symbolic analysis for validated SPD sequences with fixed device storage

## 2026-12-28 · 装配力与剩余间隙的联合灵敏度

**影响** [装配公差](docs/fit_sensitivity.md)支持反向传播静态压力和未接触处的初始间隙。仅考虑压力可能改变导数符号。增加静态集合、闭合弧数量与滑移遗漏检查。

**复核** 运行 `tests.test_shroud_installation`、`tests.test_shroud_peaks` 及三档网格对照。仅移动静态开口点时，原网格最不利方向没有改变任何预载，响应斜率仍约为 0.03086 μm/μm。限局部固定接触集合。

- [7698bd1](https://github.com/tianshao1992/nhp/commit/7698bd1127617f691b7b9d8672aaeba6cdbecf79) Differentiate installed clearances and preload together and reject unresolved contact sensitivities

## 2026-12-28 · 全环扰动、瞬态增益与弱失稳

**影响** 对正压力的双切向接头增加[入滑投影](docs/jenkins_cycle.md)、[整环变分](docs/jenkins_ring.md)与[脉冲能量核算](docs/jenkins_budget.md)。单法向模型另作[临界绕数](docs/shroud_critical_winding.md)、降阶误差检查和[端口折点](docs/shroud_port_folds.md)全阶复核。两种模型的稳定性结论分开使用。

**复核** 运行 98 项 Jenkins 测试，以及 `tests.test_shroud_mesh_symmetry`、`tests.test_shroud_projected_winding`、`tests.test_shroud_critical_winding` 与 `tests.test_shroud_port_folds`。正压力算例用独立 Newmark 轨道核对入滑及扰动增益。低维降阶误差不足以确定圈数时保留未决。

- [9bf5c82](https://github.com/tianshao1992/nhp/commit/9bf5c82ed8ac5ff8b01e232d3408f75f7ecf53bc) Resolve weak disk instabilities and verify phase-dependent impulse growth across slip events
- [b1d9c23](https://github.com/tianshao1992/nhp/commit/b1d9c23c46f0fa276a66d7bbd7124c1e14db6ef1) Solve unilateral installation loads and compare fixed-fit and fixed-preload shroud resonances
- [17a1f2b](https://github.com/tianshao1992/nhp/commit/17a1f2b1294eacf037a282362929ac6ad2143595) Reuse closed-contact transfers and distinguish friction memory decay from structural instability
- [285a437](https://github.com/tianshao1992/nhp/commit/285a4379bdf9ae962ef96a27b279a91f20097099) Resolve pointwise shroud preload sensitivities and verify joint minimum of the forced peak
- [a60dd35](https://github.com/tianshao1992/nhp/commit/a60dd351648c07090bbc1989318e68ee5483189e) Track transverse boundaries, growing modes and folds under H8 mesh refinement

## 2026-12-28 · 叶冠装配、局部压力与耗能导数

**影响** 建立[法向装配](docs/shroud_installation.md)、逐节点[峰高压力导数](docs/shroud_pressure.md)及闭合接头记忆检查。将[三解和两折点](docs/shroud_branch_resolution.md)的离散滑移与连续事件积分并列，检查摩擦功、伴随导数和非物理的全粘判断。

**复核** 运行 `tests.test_shroud_pressure`、`tests.test_shroud_branch_resolution`、`tests.test_shroud_work_sensitivity` 和 Jenkins 接触测试。中幅解每弧 16 个间隔时，伴随和差分共同漏掉摩擦系数的影响。固定压力与固定过盈必须分别求导。

- [5dd7289](https://github.com/tianshao1992/nhp/commit/5dd7289b0375df421446467017f3c94d72953784) Trace stiffness reversals on matrix-free sections and resolve transient energy growth across the full disk
- [4c4f630](https://github.com/tianshao1992/nhp/commit/4c4f6306bbf09ac468201a6b0b83873a2a29c6e4) Check two-tangent shroud Floquet multipliers with slip-entry saltation and independent Newmark replay
- [ca91907](https://github.com/tianshao1992/nhp/commit/ca9190768563a6adce4560f38e8742c5f842539d) Expose missed slip and false zero work sensitivities on three shroud branches and two folds
- [1e1394e](https://github.com/tianshao1992/nhp/commit/1e1394e34adbf9e908a620614716447670aeb745) Verify shroud fold directions and reject unresolved Krylov reductions in Hill counts

## 2026-12-28 · 稀疏测试顺序与环境隔离

**影响** PARDISO、工业矩阵和气藏测试只替换 Python 读取的环境副本，避免 Windows 在还原整个进程环境时删除原值为空的变量，导致后续 Git 子进程出错。求解器行为不变。

**复核** 已复现 PARDISO 测试先运行时日志测试中的 Git 初始化失败。修改后运行 `python -m unittest tests.test_pardiso tests.test_industrial tests.test_reservoir tests.test_changelog` 涉及的模块及相关回归，112 项中 106 项通过，6 项设备测试在 CPU 模式跳过。逐组检查子进程中的空值数量及 Git 退出码。

- [05ace24](https://github.com/tianshao1992/nhp/commit/05ace246928a260ce3ed19ac441fb88bec4d05f4) Keep sparse benchmark fixtures from clearing empty Windows environment values

## 2026-12-28 · 稀疏求解的尺度保护与逐列验收

**影响** [有限元接口](docs/fem.md)补充了 Schur 单列、分批、重排和块 PCG 的量纲反例。高风险列缩放后求解，分别核验原始和对角加权残差。不能无损缩放的 Schur 载荷将明确报错。实数 PARDISO 输入先归并重复坐标，保护调用方的 CSR 数组，与 PCG、Schur 和固定界面降阶共用相对对称性检查。Craig–Bampton 在质量内积前缩放非零修正方向。复数一般矩阵和单列 PCG 的接口不变。

**复核** 已运行 `python -m unittest tests.test_pardiso_inputs tests.test_pardiso tests.test_fem_reduction tests.test_block_pcg tests.test_pcg tests.test_schur tests.test_residual` 涉及的模块，另测有限元装配、降阶算例、说明页和日志。此批专项仅用 CPU，设备项单独复测。Schur 的限步失败与充足预算均按独立回代复核。对称性错误在原生求解前拦截，实矩阵复用与逐次分解用已有 NASA 4704 输入和合成扰动核对，不能据此推断其他稀疏模式的加速比。

- [6e99fd1](https://github.com/tianshao1992/nhp/commit/6e99fd12a745949dacc2522887d5e331f29e8ff5) Explain unit-sensitive sparse acceptance and reproduce the false Schur convergence
- [724e360](https://github.com/tianshao1992/nhp/commit/724e3604be0405918fd7eea99c537358dd8a7d88) Preserve weak Craig-Bampton correction directions before mass normalization
- [ba667ca](https://github.com/tianshao1992/nhp/commit/ba667ca55a73ca2f9df092f50753e40d1b32ba56) Validate assembled CSR symmetry across scales before PARDISO and SPD solves
- [0b5f1e7](https://github.com/tianshao1992/nhp/commit/0b5f1e7c65c553a247a29f83925ea1135864b6ef) Rescale extreme Schur loads per panel and verify restored displacements
- [aae8d1e](https://github.com/tianshao1992/nhp/commit/aae8d1ea850c9cf221431b8ed5c3adf7c84a3fb6) Guard block PCG energy and per-column residual checks under stiffness rescaling

## 2026-12-28 · 稀疏复用、扫频终点和分阶段切线求解

**影响** [稀疏求解与非线性校正](docs/reuse_and_checks.md)涵盖分层复用、分组复移位、全场与切线残差的尺度保护、解析间隙投影复用和终点重试。FrequencySweep 的种子与终点继承 max_err，显式 newton_options 优先。[Warp 叶冠](docs/warp_distributed.md)可选设备整周返回与投影、单窗判别、分块柔度乘法和分方向选择求解器。默认继续使用原 Warp 路径。

**复核** 9a6b481 的 844 项整库标识在三端均通过，其中一端先跑 CPU，再单独补测 12 项设备测试。双机五组 H8 叶冠和三组构造解以 90ad0df 验证。后续对齐基准预处理与回代顺序，17 项相关测试及四轮配对通过。复算用 `python -m research.sparse_solvers.reuse_benchmark --repeat 4` 与 `python -m research.cuda_fem.warp_distributed --device cuda:0 --repeat 3 --compare`。六项教程与日志测试通过。计时仅适用于实测配置，区分首次校准、暖态和构造解。

- [7d0ca33](https://github.com/tianshao1992/nhp/commit/7d0ca33776005426b7bfa8f269054dbf97dfd13a) Document sparse reuse, sweep recovery and measured Warp dispatch with runnable examples
- [312b780](https://github.com/tianshao1992/nhp/commit/312b78073f6282860de433847dc6d894dbcc2216) Match preprocessing and report paired sparse timings without interleaved replay
- [9a6b481](https://github.com/tianshao1992/nhp/commit/9a6b481695e686247fb00753bb4e901e22926f0a) Pair sparse factor reuse and shifted sweeps with independent field checks
- [f238170](https://github.com/tianshao1992/nhp/commit/f238170479def4179bbd8771ddaad895bb67d7ed) Respect sweep tolerances and retry failed endpoint corrections from the bracketing chord
- [9248ca0](https://github.com/tianshao1992/nhp/commit/9248ca0a130c82eab1b1a46390f0fc383672f680) Reuse identical analytic gap events and reconstruct sampled histories on demand
- [d8dbdd4](https://github.com/tianshao1992/nhp/commit/d8dbdd4f2f6fe867c4790f1379c0bbe2dd39b250) Reuse one factor for uniform or uncoupled layers and batch verified shifted Krylov solves
- [90ad0df](https://github.com/tianshao1992/nhp/commit/90ad0df5ac2119eabb919c486b44e9d05c39a7c0) Close sliding histories on device and benchmark verified CPU and Warp tangent dispatch
- [4d5a62b](https://github.com/tianshao1992/nhp/commit/4d5a62bb4e47e0418f19993484255455eb49bfa1) Preserve relative harmonic force checks across load scales

## 2026-12-28 · 半角向量传递与力积分对照

**影响** 增加可选的双切向滑移力投影，逐步归一化并在摩擦半径急变时细分。默认仍按角度积分。[方法与失败例](docs/jenkins_half_angle.md)区分局部投影耗时和整个寻峰耗时。

**复核** 运行 `tests.test_jenkins_half_angle`、开闭弧相关测试及四组 H8 预载脚本。与原连续力最大差在 6.59×10⁻¹⁴ N 内，短滑移未必加速，窄弧超出细分预算时拒绝。

- [d4adae4](https://github.com/tianshao1992/nhp/commit/d4adae4808b7e5c7ce439af90bb401f39fed47a3) Cross-check two-tangent slip forces with optional half-angle propagation and guarded local refinement

## 2026-12-28 · 全阶错开解与有限阶增长指数

**影响** [全环校正](docs/shroud_full_symmetry.md)分别定位擦边、折叠和同频多解。[绕数](docs/shroud_winding.md)按空间波数分块并控制每一步的相位变化。适用于单法向模型，不能推断双切向接头的稳定性。

**复核** 运行 `papers.2018_instability_boundary` 下 `full_symmetry`、`symmetry_arcs` 和 `winding` 模块及 `tests.test_shroud_full_symmetry`。原网格 H7、15、31 的七组轨道复算，粗轮廓会漏绕。

- [4143892](https://github.com/tianshao1992/nhp/commit/41438926b8c9d346235ded6f633ed8635099bd10) Resolve full disk symmetry breaking and bound Hill contour steps across all wave numbers

## 2026-12-28 · 双切向连续接触的分离、变分与峰值校正

**影响** [分离端点](docs/jenkins_open.md)处理摩擦半径趋零与重新接触，按[开弧变分](docs/jenkins_open_tangent.md)和[正压变分](docs/jenkins_variation.md)求切线。允许在 Newton 最后一步复用历史，校正频率峰和预载包络谷底。

**复核** 运行 `tests.test_jenkins_open`、`tests.test_jenkins_open_tangent`、`tests.test_jenkins_variation`、`tests.test_shroud_peaks` 和[独立有限元回代与两侧重寻峰](docs/shroud_continuous.md)。H3 与 H7 同一 3 N 工况的法向刚度斜率异号，积分收敛仍需另查谐波截断。

- [f0c0229](https://github.com/tianshao1992/nhp/commit/f0c02294c99a57fdd1dba153792fa536d30176d6) Re-equilibrate continuous friction peaks with shared Gauss variations and verify gradient sign changes
- [625f5f1](https://github.com/tianshao1992/nhp/commit/625f5f109bb883aafaa68634b9c865bd55c7e9a8) Differentiate separating two-tangent arcs and resolve slow decay at lift-off
- [12f5972](https://github.com/tianshao1992/nhp/commit/12f59724f0081da8aafeb6961423bda9bfa5f61d) Resolve vanishing friction radii and recontact in continuous two-tangent histories

## 2026-12-28 · Warp 双切向圆盘投影、Newton 与伴随

**影响** [Warp 双切向叶冠](docs/warp_distributed.md)沿用分布接触的法向事件、周期闭合与锁相判据。显式选择 WarpJenkinsBalance.newton 后，设备执行双切向返回、导数推进与矩阵自由 GMRES，支持转置求解。默认 CPU 路径保留，solve 仍为 Anderson。

**复核** 已运行 27 项 Warp 专项、五组 H8 叶冠端口与全场伴随对照、三档已知解规模对照。复算入口为 `python -m research.cuda_fem.warp_distributed --device cuda:0 --repeat 3` 及 `python -m research.cuda_fem.warp_distributed_scale --device cuda:0 --repeat 3`。设备测试仅针对 return 离散，不证明未知解支唯一。

- [c125bc3](https://github.com/tianshao1992/nhp/commit/c125bc36bc1074bb4714f4bb5b790eadf52dc21e) Document the Warp shroud solver and paired EO4 validation
- [c6ada33](https://github.com/tianshao1992/nhp/commit/c6ada33ab3c6d5a784e6203c04c2772192c7ab8d) Run two-tangent Jenkins histories, phase-aware Newton and adjoint solves with Warp
- [2130538](https://github.com/tianshao1992/nhp/commit/2130538410c00655d05b69f7b9aea0524696767f) Integrate published EO4 contact model c17ae30 into the Warp feature branch

## 2026-12-28 · 叶冠分区扫频保持相位数一致

**影响** `2020_blade_root_joint` 只在 Anderson 超出步数时，保持相同初值、谐波和时间离散改用 Newton。结果新增 `iteration`，原来的 `first_failure` 继续保留。

**复核** 已运行 `python -m papers.2020_blade_root_joint.fem` 及 `tests.test_petrov_contacts`。固定 64 相位的 39 次计算通过全阶平衡及能量核验。独立双方法试验的失败位置随舍入而变，见[成对比较](docs/distributed_balance.md)。

- [3c4ee73](https://github.com/tianshao1992/nhp/commit/3c4ee7334143beec36d533ad01e71ab09797ac1b) Retry stalled shroud solves with Newton on the same phase grid

## 2026-12-28 · 相位延拓、横向失稳及对称性破缺

**影响** 双切向叶冠通过法向相位越过折点，逐谐波回代核验同频三根。单法向接头单独做波数分块、整环单周期矩阵及独立时域积分。两种接头的稳定性结论不能混用。

**复核** 已运行 `papers.2018_instability_boundary` 下 `distributed_folds`、`bloch` 和 `symmetry`。网格 1、2、3 上以 H3、5、7 重求双切向极值。见[折返](docs/shroud_branches.md)、[横向扰动](docs/shroud_bloch.md)及[整环时程](docs/shroud_symmetry.md)。

- [c17ae30](https://github.com/tianshao1992/nhp/commit/c17ae3084555cb911e2a9f5a1814152bcf5d3dca) Trace distributed folds in phase and test transverse instability and broken symmetry on the disk

## 2026-12-28 · 连续摩擦参考与局部闭合

**影响** 全周期贴合时用最小偏置与两圆盘交点改善弱收缩闭合。独立的 `jenkins_reference.reference` 计算连续滑移和离散投影误差，要求严格正压。

**复核** 已运行 `tests.test_jenkins_reference` 以及局部闭合回归，覆盖圆周滑移、单向解析功、擦边拒绝和叶冠固定轨道。见[弱收缩](docs/jenkins_closure.md)和[误差拆分](docs/jenkins_reference.md)。

- [b0973a4](https://github.com/tianshao1992/nhp/commit/b0973a49ce4bc82bd5a99d9f013bf85b1ed6cc54) Separate continuous slip evolution from harmonic projection error
- [d9af4b6](https://github.com/tianshao1992/nhp/commit/d9af4b67ae1923858182b804eeba2d69df005d83) Resolve weakly contracting slider histories with a verified two-disk seed

## 2026-12-28 · 分布式谐波平衡和受迫峰灵敏度

**影响** 加入 `JenkinsBalance` 的矩阵自由 Newton、相位锁定及转置，受迫峰必须通过两侧重平衡。全阶有限元按实际反力与伴随载荷复算。[实验 19](docs/methods/19_sampling_phase.ipynb)展示采样伪峰。

**复核** 已运行 `tests.test_distributed_balance`、`tests.test_shroud_peaks`，四档 H8 模型完成 3 N 峰值回代。见[驻点验收及适用边界](docs/shroud_peaks.md)。

- [b0f98cd](https://github.com/tianshao1992/nhp/commit/b0f98cdff722e5202ae21bb9d586f5037d0bde5b) Track distributed EO4 resonances and verify peak sensitivities with full FE adjoints
- [990a1e1](https://github.com/tianshao1992/nhp/commit/990a1e190e67f5ea531d85eb2c873120ead9f768) Solve distributed contact with phase-aware Newton and matrix-free adjoints

## 2026-12-28 · Warp 常驻静力、无矩阵 T4 与采样摩擦 Newton–GMRES

**影响** 新增 [块稀疏静力](docs/warp_static.md)、[无矩阵 T4](docs/warp_t4.md) 与[采样摩擦接触](docs/warp_contact.md)三条显式可选路径。静力迭代限定实对称正定系统。耦合 Jenkins 的 AFT 历史和方向导数用于端口 Newton–GMRES，外层回溯与独立全场复核保留在 CPU。原有装配和事件积分默认行为不变。

**复核** 运行 `python -m unittest discover -s tests -p "test_warp*.py"`，新增 15 项通过。备齐本地输入和叶冠图表后运行 `python -m unittest discover -s tests -v`，756 项通过，无跳过。三个研究入口在 Warp CPU 上完成对照，另有小网格与多接触 CUDA 单测。运行 Ruff 和文档示例检查。未将局部算子用时外推为端到端加速。

- [29d1ed4](https://github.com/tianshao1992/nhp/commit/29d1ed418f4407cea9ef6a81ac76f933052166e3) Solve static elasticity and sampled Jenkins contact with opt-in Warp Krylov operators

## 2026-12-27 · 双切向滑移的离散解析切线

**影响** `jenkins_tangent.project_and_tangent` 同时计算周期力与局部切线，区分全粘、滑移和开闭弧，模糊事件要求显式选择差分回退。

**复核** 已运行 `tests.test_jenkins_tangent`，包括方向导数、边界失败与独立重放。见[局部变分](docs/jenkins_tangent.md)。

- [c21083d](https://github.com/tianshao1992/nhp/commit/c21083d65a51da374af68d612e574a6813271dcc) Differentiate periodic two-tangent Jenkins histories and test unresolved slip

## 2026-12-27 · 叶冠分区、全阶回代与切向微滑漏判

**影响** `nhp.fem.port_receptance` 按列块投影端口柔度。`nhp.harmonic.jenkins` 提供双切向平衡、全粘反证和切向步数加密，`refine_jenkins` 默认要求连续两次通过，预算耗尽时需检查最后一项 `passed`。2019 年算例复用同一求解器。新增[加密叶冠算例](docs/shroud_patches.md)和[实验 18](docs/methods/18_shroud_stick.ipynb)。保留原有面积平均模型与论文复算边界。

**复核** 用 `python -m papers.2020_blade_root_joint.patches --split 1` 运行 SciPy 与可选 PARDISO，细网格分阶段复用相同 H8 节点柔度。核查四档网格、最多 256 对接触节点、227 条定频记录、120 个频响采样点和 12 个峰旁全阶解。保留假全粘与初次迭代失败。仅核查局部采样最大值，未验证全盘稳定性或工业叶根。重跑 2019 与 2020 两个基础算例。`python -m unittest discover -s tests -v` 本机 741 项通过。Ruff、空内核重放、82 页离线 HTML、文献索引与合集均已核对。

- [5e63f64](https://github.com/tianshao1992/nhp/commit/5e63f648d70f87d9a5c36ccd1f7e84f81e82744d) Explain FE contact resolution and reproduce missed slip in numerical lab 18
- [d0bf7c5](https://github.com/tianshao1992/nhp/commit/d0bf7c51a188afa36afc995f760b5b1bbb05cb96) Verify distributed shroud contact with refined H8 sectors and successive time-grid checks
- [1ab1404](https://github.com/tianshao1992/nhp/commit/1ab140423570201a7dc1e3ce627f6844f35c2acf) Check two-tangent stick feasibility between samples and refine friction histories
- [0478082](https://github.com/tianshao1992/nhp/commit/0478082e3ef8725b9323dc4315d058abfba10a1b) Condense sparse port responses in bounded blocks without retaining full fields

## 2026-12-27 · Petrov 逐篇有限元类比、网格加密与多解核验

**影响** [论文索引](papers/README.md)中 30 篇 Petrov 文献均有独立八叶盘类比，保留原模型输入与复算范围。新增旋转晶体、静力开离、行波失谐、合成标距信号、对称破缺、扫频和多种接头模型。`nhp.fem.refine_h8` 按拓扑细分 C3D8，`papers.disk.problem` 增加 `split` 和 `solver`。可选单线程 PARDISO，默认 SciPy。新[网格实验](docs/disk_refinement.md)按谐波分解动态刚度，回代核查峰值、预压灵敏度及三个共存解。

**复核** 本机执行 `python -m papers.fem`、五档 `python -m papers.2010_reduced_frf.refinement --max-split 5 --solver pardiso`、`python -m papers.2018_instability_boundary.mesh_folds --split 1 3 5 --solver pardiso` 及两档 SciPy 对照。最大扇区 128,160 个自由度，整盘等效 1,025,280 个。折叠线为 H7 降阶结果，未计算全盘稳定谱。教学 Notebook 从头运行并显示 36 幅图，`python -m unittest discover -s tests -v` 本机 726 项通过，Ruff、文献阅读页、离线 HTML 和合集已核验。原文页及计算输出仅留本机。

- [452b213](https://github.com/tianshao1992/nhp/commit/452b213695ae0e7e33c6be8fb4f115cef4b59853) Complete FE analogues for the 30 Petrov studies and document mesh and harmonic checks
- [6dc6c04](https://github.com/tianshao1992/nhp/commit/6dc6c04e51e2f347f9a7ca1cace0b263dd9f4eb1) Refine conforming H8 shrouds and verify nonlinear peaks and coexisting branches by full FE recovery

## 2026-12-27 · 接触跳阶、两周期独立核验与幅值校正加速

**影响** `AdaptiveContact` 新增可选的 `max_skips`、`odd_rtol`、`odd_atol` 和 `predict_order`。校正失败可有限次跳阶，重启后重新确认。两周期弱信号检查要求外力无奇次项。`correct_amplitude` 可接收 `AmplitudeTangent`，复用两次线性求解，固定参数切线奇异时仍需完整增广解法。`contact_adaptive` 先保存频域选择，再以独立两段射击核验，`--retry-seed` 可在首阶预测失败时尝试非零幅值夹区。默认的单周期路径和稠密幅值校正接口保持兼容。

**复核** [实验 17](docs/methods/17_contact_adaptive.ipynb) 和[复算指南](docs/contact_adaptive.md)给出配对命令。三个高刚度目标的六条路径经跳阶后逐对复核。首批十点按比例升阶全部通过，新增八点有一点超出夹区且时域复核不一致。局部计时含预热的 12 对通过精度检查，不能外推整套求解开销。`python -m unittest discover -s tests -v` 本机 697 项通过，Ruff、空内核执行、离线公式和链接检查通过。验证限于所述接触链和局部解族。

- [5dc5e48](https://github.com/tianshao1992/nhp/commit/5dc5e48111d4ade2c9251c239187ad3fd6bdd027) Demonstrate contact order failures and paired correction costs in lab 17 and the offline guide
- [8b615e9](https://github.com/tianshao1992/nhp/commit/8b615e99612631dcc80b3fcec6d740f5015f4cac) Recover missing first-order seeds inside the amplitude bracket while preserving failed controls
- [7f69068](https://github.com/tianshao1992/nhp/commit/7f69068365dc2effafdb891f881b87bea8c4a9b1) Reuse factored contact tangents for matrix-free amplitude sections and paired timing checks
- [eb099a4](https://github.com/tianshao1992/nhp/commit/eb099a4a706c16b03e3302b40a91999ba09ffa48) Compare local and geometric enrichment against two independent time checks near a flip
- [1b29d2e](https://github.com/tianshao1992/nhp/commit/1b29d2efa05803b579be4f776df728e6dfed69db) Continue alternating time segments from a single-period multiplier and verify the full return
- [9da2a9e](https://github.com/tianshao1992/nhp/commit/9da2a9ebe443d29ebd68e259573c0f1fe2c05445) Check doubled contact spectra and probes against the alternating displacement scale
- [81091d9](https://github.com/tianshao1992/nhp/commit/81091d9f0dddafd558f5b3bc5b106007b2110da0) Restart contact enrichment from the last balanced order after bounded correction failures

## 2026-12-27 · 接触折返、奇次幅值延拓与近临界重放

**影响** `nhp.continuation.correct_amplitude` 在指定实系数范数下释放一个参数，沿非零种子的方向校正。四节点摩擦分离研究新增 `contact_limits` 和 `contact_amplitude`。前者从两侧核对刚度局部极大值，允许单独指定交点校正器与容差，失败留空并保留原因。后者在相同阶次比较固定刚度与奇次幅值预测，分开记录单阶、跨阶和稳定性。两周期射击在待修正量过大时从相同初值用混合算法复算。接口沿用现有谐波和弧长配置，未改动默认扫频路径。

**复核** [实验 16](docs/methods/16_contact_amplitude.ipynb) 与[复算指南](docs/contact_limits.md)给出配置和验收线。已运行 H351、H383、H415 双向弧及交点容差对照，两周期从 H479 至 H1119 分两组核验。单阶通过可能在下一阶反弹，零交点仅限已追踪局部弧。`python -m unittest discover -s tests -v` 本机 685 项通过，Ruff、空内核执行和离线指南检查通过。未检验其他模型上的临界尺度或全局解支完备性。

- [1d43c24](https://github.com/tianshao1992/nhp/commit/1d43c240bdbd5d4115fa145fbc01726a9be3c4f1) Explain high-order fold shifts and near-neutral contact orbits with a reproducible lab
- [75330fe](https://github.com/tianshao1992/nhp/commit/75330fe7f3e8f248f2223fa4b5a9ef8ae2767e58) Keep rejected fold intersections separate from measured zero counts
- [d472f45](https://github.com/tianshao1992/nhp/commit/d472f453ef4909b7c1458de0b25ff0c821331220) Separate fixed-stiffness correction accuracy from the contact fold search
- [3e8ea91](https://github.com/tianshao1992/nhp/commit/3e8ea9101718c453e136665a952da1f9c74483bc) Check unresolved shooting updates before classifying near-neutral two-period orbits
- [238958c](https://github.com/tianshao1992/nhp/commit/238958c66e10e5cbd5dda86783b3b73fad6dedf3) Compare fixed stiffness and odd amplitude predictors on the doubled contact branch
- [7ae0149](https://github.com/tianshao1992/nhp/commit/7ae0149caca3419d9219ad4edb06074489f34b94) Check fixed-order contact intersections by tracing both flanks from opposite roots
- [a7233be](https://github.com/tianshao1992/nhp/commit/a7233be2a1055dcfe99c29c01ff25cae95c09475) Add normalized amplitude correction for nonzero response branches

## 2026-12-27 · 近共振时间参照的初态消元与固定刚度跨阶复算

**影响** [带外共振](docs/contact_survey.md)的分段时间参照在七变量校正停滞时，先以切换相位为未知量，解四维线性周期条件消去初始机械状态，再回到完整方程精化。原闭合阈值和段内不等式保持不变。[高阶接触](docs/contact_krylov.md)补充用同一初值绕开校正失败阶次的对照。该升阶顺序仅用于实验，未改变默认行为。

**复核** 重现第 17 次谐波附近的求根停滞，核对 105 组默认与强制消元参照。补充模拟停滞的回归。两个指定刚度保留 H383 的失败，改变升阶序列后分别核对两支的事件和时域乘子。已跑 `python -m unittest tests.test_adaptive_contact`、全库 673 项回归、Ruff 和 `python -m docs.build_guide`。跨阶后的解支仍需重新识别，不能由某阶校正失败推断无根。

- [ba34366](https://github.com/tianshao1992/nhp/commit/ba34366f97d3739e5f891d652944033e4e798b07) Explain periodic state elimination and a fixed-stiffness order restart near grazing
- [829474e](https://github.com/tianshao1992/nhp/commit/829474eb49e7267d6b831bf2d50d84f380f8b403) Eliminate periodic initial states when the near-resonant affine reference stalls

## 2026-12-27 · 摩擦折返的灵敏度、三条周期解与倍周期响应

**影响** [实验 14](docs/methods/14_turn_sensitivity.ipynb)与[实验 15](docs/methods/15_contact_family.ipynb)补齐了[折返与两周期验证](docs/contact_family.md)。`nhp.continuation.turn_gradient` 在光滑简单折返处用一个转置方程计算极值的参数导数，输入为同一尺度下的双精度雅可比、切线和参数列。`contact_survey --gradient` 输出三个接触参数的对数灵敏度。`contact_validation` 可选 `--extend` 沿局部峰两侧延伸，或用 `--retrace-from` 跨过前段折返后从主搜索下界逐阶重走。默认沿用原加载与局部传递。新实验 `contact_family` 核验一条弧上的多个候选，利用开离截面的扰动给出两周期种子，按半基频和第二驱动谐波重求。

**复核** 实跑两组起始阶次和弧长步长的三支核验、稳定性根搜索、两周期重启及三个工况的邻点差分。加入退化转点、单边差分、换支、重复单周期和功平衡测试。已运行 `python -m unittest discover -s tests -v`、Ruff 检查、两本实验空内核执行、`python -m docs.build_guide` 和 `python -m docs.build_pages`。逐项核对公式、图和链接。结果限于给定四节点链和加载路径，不证明分支完备性或分岔正规形。

- [daa06b7](https://github.com/tianshao1992/nhp/commit/daa06b799992de6a813a36f0025c14afdb87687d) Teach turn sensitivities, triply coexisting responses and two-period verification with executed labs
- [2d4c3d6](https://github.com/tianshao1992/nhp/commit/2d4c3d6c23ae770c546290099ee7501bd4d98a32) Retrace each restart order from an earlier loading arc when contact peaks drift beyond a local chart
- [06465cb](https://github.com/tianshao1992/nhp/commit/06465cb9dec506fb7dca2d7d96dbb79807182c38) Verify coexisting contact orbits, a stability crossing and a distinct two-period response
- [fc6f7ae](https://github.com/tianshao1992/nhp/commit/fc6f7aea7e0ade8bdc492488a34bab08e9fdc475) Differentiate a smooth turn value with one bordered adjoint and check contact gradients
- [ecdaafb](https://github.com/tianshao1992/nhp/commit/ecdaafb9212519d3fd1fd2226aa619719aae9c16) Extend both flanks of a transferred contact turn before repeating the peak search

## 2026-12-27 · 短促重接、高阶谐波与矩阵自由校正

**影响** [实验 13](docs/methods/13_contact_krylov.ipynb)与[掠碰教程](docs/contact_krylov.md)比较开离试算峰、区间卷积、接触切线乘积和尾部力积分。单个耦合解析接触端口可通过 `krylov_order` 选择 Newton–GMRES，默认仍为 LM。`AdaptiveContact.margin_factor` 正值启用驻点余量检查。补全零摩擦、全周期贴合和微量残差处理。重接猜测、固定刚度重启及缺根重试分别记录，保留原始失败与目标分母。

**复核** 实跑驻点检查开关、同初值三路校正、固定轨道尾项积分、超短重接的变分和差分、逐阶消失又出现的根对。对照同时切换、无效差分、极小更新和重复根的回归。执行 `python -m unittest tests.test_fourier tests.test_contact_cycle tests.test_adaptive_contact tests.test_contact_harmonics tests.test_contact_shooting` 所覆盖用例及全库检查。局部计时不包含完整载荷路径。余量检查只能否决停阶。

- [8bd733a](https://github.com/tianshao1992/nhp/commit/8bd733a4ff1d3600672011c7ba1d7f92d539a7d1) Explain missed recontacts, harmonic restart and measured matrix-free tradeoffs
- [3c3b20f](https://github.com/tianshao1992/nhp/commit/3c3b20feef1884a676a127ced34eabea96581223) Retry missing fixed-stiffness pairs without discarding covered targets
- [0236b3a](https://github.com/tianshao1992/nhp/commit/0236b3a3c97f5cca7760cc878ab9144dd0414f25) Exercise the real time-reference schema in the ambiguous-orbit regression
- [e03b44e](https://github.com/tianshao1992/nhp/commit/e03b44e99689f8a400f659d4e2deb7c14a0fe783) Reject competing contact switches and verify grazing tangents with adjacent extrapolants
- [1e5d8d0](https://github.com/tianshao1992/nhp/commit/1e5d8d00c5e2ad6569183a7c7f9a6206e9f9fff4) Respect frictionless, fully preloaded and tiny-residual port limits
- [cead3b3](https://github.com/tianshao1992/nhp/commit/cead3b3705e764c1b2def317012e07bd3bd2d7f5) Bound high-order traction tail quadrature with local Fourier expansions
- [ee4c0c7](https://github.com/tianshao1992/nhp/commit/ee4c0c7cd891f7c7ae46b0e922228d5403d062a8) Reseed shooting from freely detected recontacts without crediting a rejected harmonic orbit
- [2c39aac](https://github.com/tianshao1992/nhp/commit/2c39aaced9eea423d594fb6ba83a3205f1e1646e) Rebracket a fixed target at a later order and keep time-domain checks independent of tighter stopping
- [d7163bb](https://github.com/tianshao1992/nhp/commit/d7163bb50f84bd688e01bb92fd1f6646ea951efd) Expose high-order Krylov validation and initialize shooting from value-only event panels
- [0de780f](https://github.com/tianshao1992/nhp/commit/0de780fbcd200bbff54a7c31b433a83ced3e7582) Add opt-in Newton–GMRES with a low-harmonic LU preconditioner for coupled event contact
- [92a2032](https://github.com/tianshao1992/nhp/commit/92a203240d22c798d6836780550f4ef7032ea21a) Apply event Fourier moments by convolution and evaluate coupled friction tangent products without dense blocks
- [914ea8c](https://github.com/tianshao1992/nhp/commit/914ea8c6b816c1c1a3503e4e817fda668421bd35) Refine isolated near-grazing Fourier cells with local curvature before polynomial fallback
- [d36ad08](https://github.com/tianshao1992/nhp/commit/d36ad0842decb4abc49cd6831054d4602884aedb) Propagate mechanical perturbations through contact memory and cross-check shooting near grazing
- [df533c3](https://github.com/tianshao1992/nhp/commit/df533c3d227b8f15d2fe8762531e8ce899bceab0) Check the margin at stationary normal forces before trusting unchanged contact events

## 2026-12-27 · 带外共振、折返搜索与时域独立核验

**影响** [实验 10–12](docs/methods/README.md)和[算法说明](docs/contact_survey.md)演示新谐波试探、弧长截面上的驻点精化、跨阶传递与锚点回退。复用 Fourier 和差项与摩擦切线。新增 `refine_turn`、`turn_sections` 与固定端口的 `ContactHarmonics.recover`。按阶复核全场与功，保留试探失败和未覆盖请求。时域使用接触宽度重求峰顶，自由积分在开离段内另查法向极大值，乘子用返回映射差分核验。

**复核** 已复算失谐带外共振、峰下双支、峰上失败、未夹住首峰、经验带误判和新频率与预载留出样本。实跑 `contact_resonance`、`contact_survey`、`contact_window`、`contact_validation`，空内核运行实验 10–12。周期射击用谐波解初始化，独立检查相位与闭合。三阶经验区间只辅助安排计算，不用作排除解支的证明。

- [d55456f](https://github.com/tianshao1992/nhp/commit/d55456f0efc7d1caa83fd7a04cbe0492a356e07c) Teach omitted resonance, moving contact folds and free-event checks in three executable labs
- [b720b60](https://github.com/tianshao1992/nhp/commit/b720b60e5b1bda51091b025f4046c8ae004efae4) Keep requests visible when no peak is bracketed and separate screening from root coverage
- [2465433](https://github.com/tianshao1992/nhp/commit/2465433123d0bd2b5133596bade96c04e32e876c) Stop before carrying a failed field or work balance into higher harmonic orders
- [ab06b82](https://github.com/tianshao1992/nhp/commit/ab06b82706f27705d69ab0c0d875adbdb2c29280) Screen fixed targets against three successive contact maxima with an unresolved state
- [dfbaafc](https://github.com/tianshao1992/nhp/commit/dfbaafc5c9f885821f2bf63e124ef549c8f4babc) Restart stalled affine shooting once and check a detuned seventeenth harmonic
- [4e98d99](https://github.com/tianshao1992/nhp/commit/4e98d99c79df5a71e84f25aa692e1491bfccbbfb) Rebracket from the original rising flank when a lifted contact chart fails
- [dfc75f8](https://github.com/tianshao1992/nhp/commit/dfc75f8859f06b8c3aeb690f5fa028b98abc799b) Transfer directed contact maxima across harmonic orders when fixed-stiffness roots disappear
- [cdc0b7a](https://github.com/tianshao1992/nhp/commit/cdc0b7ae728d0de0742c0c08cb0f5ef97426b028) Reuse nearby transverse sections and recover arc fields without moving a singular endpoint
- [ee0a575](https://github.com/tianshao1992/nhp/commit/ee0a575038f9f220fac250cb19ebe9a67f9d52c6) Keep unresolved targets in coverage and test all stopping rules against both orbits
- [4f4322f](https://github.com/tianshao1992/nhp/commit/4f4322f5ebfb0cafbea96af71bd665478038d20d) Select return-map perturbations by self-consistency and audit both sides of time maxima
- [61cf087](https://github.com/tianshao1992/nhp/commit/61cf08749d54748fb61f3640b08e1ae0afa120e1) Preserve corrected orders on failed probes and veto residual rebound
- [47d8c49](https://github.com/tianshao1992/nhp/commit/47d8c49decbbe16614c515330f42e2257863d5e5) Check both sides of turns and count crossings in the scaled stiffness window
- [a946960](https://github.com/tianshao1992/nhp/commit/a946960e9382c54e49638aaa03c2b63d7b7dcf6f) Rebracket nearby roots after enrichment and audit order decisions on new operating points
- [0f6b156](https://github.com/tianshao1992/nhp/commit/0f6b15600fc791eec54b7c92e4181f1d97502829) Check stiffness maxima in time via contact width and remove incoming event roots
- [16ab4aa](https://github.com/tianshao1992/nhp/commit/16ab4aaaa177a4fd546f0f9fcdc3896d2f4912ed) Probe omitted harmonics before accepting contact order and test resonant false stops
- [615740b](https://github.com/tianshao1992/nhp/commit/615740b20b2047ae07436b7badcbebb187a7b969) Survey stiffness windows and validate changing contact sequences with free event replay
- [4de3a70](https://github.com/tianshao1992/nhp/commit/4de3a706f43b2b12578d5a23b38a42e38812cdd8) Refine reversal points on a chord and recover hidden stiffness crossings
- [ebc6be2](https://github.com/tianshao1992/nhp/commit/ebc6be29363f2cc474fed9a047e608b87a044b30) Reuse Fourier sum and difference terms and assemble friction tangent columns directly

## 2026-12-27 · 纯频域双支搜索、停阶对照与验证流程

**影响** [实验 09](docs/methods/09_contact_discovery.ipynb)和[算法对照](docs/contact_discovery.md)演示从刚度加载路径获得谐波初值、用伪弧长找回程根、逐段选阶，再独立核验。新增 `research.sparse_solvers.contact_discovery`，只在指定 `--audit` 且频域决策已保存后运行射击，不向求解器传入预期模式。原 `AdaptiveContact.solve` 增加可选 `on_step`，每个已完成的校正阶次回调一次，异常仍向调用者传播。实验保留已完成的历史，区分失败阶次和末次成功阶次。更新 [开发流程](AGENTS.md)，要求用同工况对照说明数值技巧的收益、代价、反例和适用范围，并在交付前执行测试和文档复查。

**复核** 已执行 `python -m research.sparse_solvers.contact_discovery --audit`、刚度 562.67 的失败对照、弧长步长减半与 DOP853 复核。已从空内核运行第 09 本实验，执行文档代码、`python -m unittest discover -s tests -v`、Ruff、`python -m docs.build_guide` 和 `python -m docs.build_pages`。检查了离线章节、公式和本地链接。算例限于既定耦合链和已选加载路径上的局部折返。采样高点不能代替精确折点，离散双根与连续两次通过也不能保证找全解。

- [ce49ef6](https://github.com/tianshao1992/nhp/commit/ce49ef66d92a281e595e4d780c47e0fb17877ebb) Compare contact discovery and stopping rules in a reproducible ninth lab and guide
- [fdd577a](https://github.com/tianshao1992/nhp/commit/fdd577a0ab0460a10e7abb18f8eec98f7c6d9756) Report failed and last successful harmonic orders separately on continuation paths
- [0c727f7](https://github.com/tianshao1992/nhp/commit/0c727f72132b4fb28204f18018b5ef7ff7d53366) Discover contact pairs by harmonic continuation before independent shooting checks
- [cb4729a](https://github.com/tianshao1992/nhp/commit/cb4729ac3a0676ce66c5f73dd2d2bbdb7a38d6af) Require reproducible numerical comparisons, regression tests and reader-facing guides

## 2026-12-27 · 摩擦分离的逐段选阶与高阶事件定位

**影响** [选阶方法](docs/harmonic.md)新增可选的 `nhp.analysis.AdaptiveContact`。单个二维事件摩擦端口升阶后，核对相对于激励的切换相位、每段时长、整体和分方向振动系数、峰力和功。默认连续两次达标才停止。若预算耗尽仍返回末阶平衡解及未通过的原因。原 `AdaptiveHB` 接口不变。双精度 H64 及以上先用曲率界尝试划分异号区间，不确定时回退到驻点法。两种微分后端仍用连续事件投影。[分支核验](research/sparse_solvers/README.md)增加 `contact_refinement`，将跨阶自洽与分别对照两条时域轨道的事件核验分列，拒绝归属不明的结果。

**复核** 已运行 `python -m unittest tests.test_event_brackets tests.test_adaptive_contact tests.test_contact_shooting`、Ruff、选阶文档算例及离线构建。用独立 DOP853 时程和 FFT 检查射击初值的 Fourier 归一化与相位。对两档法向刚度逐支运行 `python -m research.sparse_solvers.contact_refinement --targets 562.645 562.6` 和扩展阶次表，另在同一输入上复核新旧定位路径的事件、力和切线。双支研究的首阶由时域解初始化，预期模式已知。另对比了从三阶线性响应启动的解析微分和自动微分，单阶校正失败时不自动更换初值。有限阶一致性不能排除共同漏检，也不能证明找到所有周期解。原双机基准保持独立。

- [6a0eac8](https://github.com/tianshao1992/nhp/commit/6a0eac81f13d4b3f74bbdccfe2fc0112a608b31e) Test both derivative backends on a separating, sliding orbit seeded at order three
- [2271c3e](https://github.com/tianshao1992/nhp/commit/2271c3e6fc449b9960651222d4774e56937a443f) Explain event-aware order selection and the two-branch reproducibility checks
- [7836126](https://github.com/tianshao1992/nhp/commit/7836126f602b9e73a97f6deb17b9446f3491417d) Bracket high-order events with curvature bounds and reject ambiguous branch matches
- [de587a1](https://github.com/tianshao1992/nhp/commit/de587a1f18baef42b15d844a4fd402ea14c10083) Cross-check each refined slip interval against both shooting branches
- [45c9e26](https://github.com/tianshao1992/nhp/commit/45c9e26ba7f5e4aa5bd81169a6318fe10abe4329) Require interval, phase and response consistency when refining contact harmonics

## 2026-12-27 · 接触端口折返、多重射击与掠碰核验

**影响** [接触研究命令](research/sparse_solvers/README.md)新增 `contact_branch`、`contact_shooting` 和 `contact_duration`。在四节点二维链上复用原弧长校正器追踪法向刚度。分别在目标刚度和更高谐波阶次重解，再以事件相位和中间状态作多重射击。计算强迫周期返回映射时一并消去事件时刻与内部状态。检查开离段内部法向力的局部极大值，并用第五次接触时长区分同一刚度的周期解。拒绝负粘着时长后可另试重接即滑移。这些是局部研究方法，未改变通用求解器或原双机基线。修正离线公式的下标渲染。工业命令测试临时屏蔽外部 `NHP_RUN_PARENT`，退出后恢复，防止测试清单写进实际试验目录。

**复核** 已运行 `python -m unittest tests.test_contact_branch tests.test_contact_shooting tests.test_campaign`、相关接触回归和 Ruff。本机运行了两组弧长、升阶、射击、时长延拓及三方向补测。DOP853 从同一初态独立检测事件，另对 16 个初始分量做两档中心差分。闭合不等于满足接触条件，增长率只适用于验收过的既定事件序列。区间内有限采样和局部延拓不能排除漏解，改变刚度后的轨道需单独解释。新提交的双机补测方案与原固定版本分别运行。

- [10f0ed6](https://github.com/tianshao1992/nhp/commit/10f0ed6c480edc2d9b53f114bca0b593abc46070) Isolate industrial test manifests from an inherited campaign output directory
- [8f1cce6](https://github.com/tianshao1992/nhp/commit/8f1cce6a7bd4b8d36410e923fe2139496f70b3c2) Render phase and stiffness subscripts in the offline contact guide
- [be49ea2](https://github.com/tianshao1992/nhp/commit/be49ea2567c082f5d5b99e3471968fedbc539fa1) Cross-check five-impact cycles with DOP853 and document isolated follow-up tests
- [0f4a842](https://github.com/tianshao1992/nhp/commit/0f4a8424a8932c68842e68cd948365dbe7202ad6) Separate grazing from a periodic fold by continuing the fifth contact duration
- [5d1ebb5](https://github.com/tianshao1992/nhp/commit/5d1ebb542ea22680b41b0d41fa6af5184e495b54) Validate coupled chain orbits and moving-event Floquet maps with multiple shooting
- [1d90762](https://github.com/tianshao1992/nhp/commit/1d90762f9665d24edab3a2071168ceb5a276bf5c) Trace separated contact port folds with the existing arclength corrector and audit both roots

## 2026-12-27 · Schur 内点批量恢复与活跃载荷重排

**影响** [SchurPCG](docs/fem.md) 在分批求解时共享内点回代和全场残差乘法，仅对未通过且仍有预算的列单独重启。可选 `solve(..., batch_size=q, pack=True)` 按凝聚和粗空间校正后的实际残差重排，再按输入顺序返回结果。额外存储一份界面乘载荷列数的残差数组，单批直接跳过。默认仍逐列。`with_cache(..., actions=N, batch_size=q)` 按批宽测局部成本，N 计批作用次数。[梁和气藏试验](research/sparse_solvers/README.md)支持 `--pack --pilot`，梁可指定 `--idle` 和 `--layout` 检验首列偏差。

**复核** 已运行 `python -m unittest tests.test_schur tests.test_residual tests.test_sparse_solvers tests.test_reservoir tests.test_campaign tests.test_pcg tests.test_block_pcg tests.test_compliance` 及 Ruff。本机对照内部位移、混合载荷换序、稀疏粗空间、迭代限步、不同批宽与固定边界气藏邻域。重排不能识别所有非零载荷的求解难度。即使能准确估计剩余工作量，校准费也可能抵消缓存收益。比较时包含分区、分解、校准、回代和独立复核。

- [d8ee968](https://github.com/tianshao1992/nhp/commit/d8ee968f67b7c6b40ddf8f8b5bfc1d60278e8c80) Validate packed pilot loads in double precision and bypass single-panel reordering
- [89cc58f](https://github.com/tianshao1992/nhp/commit/89cc58fd4b669ad652dce0043feb9458be6ac75d) Test first active Schur panel forecasts against mixed order and fixed storage controls
- [d5cae3b](https://github.com/tianshao1992/nhp/commit/d5cae3bc049abfbc65bc3f5b16ce6b5e0e1072a2) Pack active Schur loads after condensation and calibrate local cache costs at panel width
- [efe9249](https://github.com/tianshao1992/nhp/commit/efe9249ee9f6a742dd43e35bf2067212c0ffdd6f) Batch Schur interior recovery and full residual checks before selective column retries

## 2026-12-27 · 弹性弱模态与同位静柔度复核

**影响** 新增 [`nhp.fem.compliance_bounds`](docs/fem.md)，为少量同位静力载荷计算驻值柔度、独立方向投影增量和可选上界。与块 PCG 共用小型能量矩阵的判秩逻辑，保留原求解器停止条件。仅适用于严格对称的实正定 CSR。矩阵界针对载荷组合的二次型，小增量不能排除遗漏软模态。[H8 试验](research/sparse_solvers/README.md)对照三列和六列插值、预条件方向、物理方向与有限步校正。`--balance` 在求解开始时加入物理粗空间，`--floor` 以精确整数运算核实小模型的谱下界，再用有理数独立核验自柔度区间。

**复核** 已运行 `python -m unittest tests.test_compliance_probes tests.test_compliance tests.test_block_pcg tests.test_adjoint tests.test_residual tests.test_pcg tests.test_multigrid tests.test_sparse_solvers tests.test_schur` 及 Ruff。本机对照分布支承和悬臂、CPU 与 CUDA、遗漏转动和面外弯曲、零扰动和限步失败。常规浮点投影不提供严格区间保证。精确验算限 512 个自由度，针对存储的双精度矩阵和载荷，不能证明网格或模型准确性。

- [bd2fb7f](https://github.com/tianshao1992/nhp/commit/bd2fb7fad8c6a3255e2d6874f05d3b2f23d1e5bb) Verify small H8 compliance intervals with integer arithmetic and test balanced coarse correction
- [1588f09](https://github.com/tianshao1992/nhp/commit/1588f09e7040f992acfa90aa6e271958fdcc3023) Compare AMG and physical compliance probes on weak supports and clamped H8 beams
- [c7242ea](https://github.com/tianshao1992/nhp/commit/c7242ea75b8351ad32152452666a98f4983c87a0) Check missed static compliance with independent energy projections and optional spectral bounds

## 2026-12-27 · 高罚刚度接触的位移表示、短窗积分与刚度延拓

**影响** [接触端口](docs/fem.md)默认从全场相减并重算力。指定 `port_atol` 后独立保留相对位移，按混合方程检查力平衡、端口残差和几何相容，另报 `field_residual` 和 `reaction_gap`。解析后端对严重相消的短法向区间使用中点展开和局部 Gauss 积分，沿用解析切线。自动微分仍用原复区间矩。`solve_lm`、`solve_receptance` 与 `ContactHarmonics.solve` 可用 `polish=True` 校正小步退出时尚未达标的方程，默认关闭。[精度试验](research/sparse_solvers/README.md)加入 H1 开离滑移制造解、固定外载链、自由初值对照以及 `--substeps` 限次对数插点。

**复核** 已运行 `python -m unittest tests.test_contact_precision tests.test_short_contact tests.test_friction_events tests.test_contact_harmonics tests.test_contact_cycle tests.test_receptance tests.test_event_reuse tests.test_analytic_derivatives tests.test_port_prediction tests.test_discovery` 和 Ruff。本机对两种微分、共同运动幅值、刚度、预载、链长和阶次作对照，用高精度区间矩复核部分短接触窗。混合解需保留独立位移，单存全场可能无法恢复反力。残差合格不能证明耗散和峰值随阶次收敛，插点也不能保证跨越折返或找到全部分支。

- [b3b4426](https://github.com/tianshao1992/nhp/commit/b3b4426f728452360389063199b1f314096f2aea) Retry rejected stiffness targets through bounded logarithmic substeps
- [604efa5](https://github.com/tianshao1992/nhp/commit/604efa575a94938d9c9652c0e835423f95473cae) Validate friction and separation against a manufactured orbit and fixed-load penalty sweeps
- [9066d2a](https://github.com/tianshao1992/nhp/commit/9066d2a5567c2b8aad40472c291b8e3bae9b83f0) Optionally correct rounded LM steps and recheck the original nonlinear residual
- [c5ec9bf](https://github.com/tianshao1992/nhp/commit/c5ec9bf3d2967298aea9d634f5f30f09dc8e2d1a) Recenter cancelling normal forces on narrow gap and friction event panels
- [14c4c2f](https://github.com/tianshao1992/nhp/commit/14c4c2fd7c6d900c753cb50f0d59e8265a25cff4) Verify independent contact coordinates alongside the displacement-only residual

## 2026-12-27 · Schur 缓存校准与独立载荷分批回代

**影响** [SchurPCG](docs/fem.md) 可在两次求解之间用 `base.with_cache(cache_bytes, actions=N)` 生成共享局部分解的对象。按预计剩余界面作用次数、实测回代和估计的凝聚开销选择局部缓存。原对象、构造时的短界面优先策略及默认零缓存不变。`solve(..., batch_size=k)` 可让独立 PCG 迭代共用多列回代，各列独立退出并复核，默认宽度 1。[对照方案](research/sparse_solvers/README.md)在梁和气藏脚本增加 `--pilot`、`--batch-size` 与含独立复核的总时间。首列校准只面向单列作用。

**复核** 已运行 `python -m unittest tests.test_schur tests.test_sparse_solvers tests.test_campaign tests.test_residual tests.test_reservoir tests.test_multigrid tests.test_adjoint` 及 Ruff。涵盖预算不足、收益排序、共享因子、稀疏粗空间、重复与零载荷、独立限步和重启。另在本机测试 H8 和固定外边界气藏邻域的批量求解与列顺序。首列可能在界面上没有有效载荷，或与后续列差异过大。校准耗时和估算误差都应计入选型判断。稠密块字节上限不限制多列求解的临时工作区。

- [cd72a5f](https://github.com/tianshao1992/nhp/commit/cd72a5fd1b1a0936a4830fa8fae1a61784f0bcd0) Share Schur products and triangular solves across independent PCG columns
- [cffc85f](https://github.com/tianshao1992/nhp/commit/cffc85fc6879e239029e1ed67360fd2647c61851) Compare first-load Schur cache calibration and full verified batch costs
- [35f69c3](https://github.com/tianshao1992/nhp/commit/35f69c3f4c47ee44a25dbbb8a6302ff8ee44ab55) Select Schur trace caches from timed local solves and remaining actions

## 2026-12-27 · 三分量块平滑、坐标旋转与同位端口校正

**影响** [弹性 AMG](docs/fem.md)新增可选 `PCG(..., preconditioner="elastic-block", candidates=B)`。在完整 xyz 节点上只改最细层的前后平滑，权重采用归一化块行范数上界。保留原聚合、粗层与默认选项。[稀疏求解对照](research/sparse_solvers/README.md)在梁和固定边界气藏邻域提供 `--block`，梁还可改变支承刚度、泊松比和分量基。逐列 PCG 的内部复核失败会保留到整批记录。同位载荷和测点可另查 `corrected_output`。研究函数 `adjoint.collocated` 可只对估计误差较大的载荷列再解增量。

**复核** 已运行 `python -m unittest tests.test_adjoint tests.test_multigrid tests.test_reservoir tests.test_sparse_solvers tests.test_schur tests.test_campaign tests.test_pcg tests.test_block_pcg` 及 Ruff，核对两层公式、旋转、非连续右端、设备一致性、逐列预算与遗漏弱模态的反例。另在本机做三向端点力和真实气藏矩阵派生子块的对照。接近不可压缩时仍需区分离散方程收敛和体积锁死。柔度校正不能证明位移场准确，筛选指标也没有误差上界保证。

- [138cd4c](https://github.com/tianshao1992/nhp/commit/138cd4c2ca7e33d3dbbaee777ef441e3f0010c53) Refine selected collocated load columns and test a missed soft mode
- [fac09c4](https://github.com/tianshao1992/nhp/commit/fac09c4d935043774447e7221c622b351f6d5268) Check elastic smoothing under coordinate changes and verify collocated compliance
- [9c92c3a](https://github.com/tianshao1992/nhp/commit/9c92c3ac95c679a7f0bcce3bac1be00df06f073d) Pair damped xyz block smoothers on the finest elastic AMG level

## 2026-12-27 · 接触加阶预报、切线复用与逐阶功平衡

**影响** [端口预报](docs/fem.md)增加 `nhp.harmonic.predict_receptance` 和 `ContactHarmonics.predict`。将低阶位移补零后重新投影目标频带的反力，分别计算冻结反力与一次耦合 Newton 试探。可选 `refine=True` 用同一份端口切线因子再作一次缺陷校正。新增频率仍需求线性体的响应列。预报不改变正式求解器的默认初值。[阶次试验](research/sparse_solvers/README.md)的 `contact_prediction` 从同一低阶解独立校正各目标阶，可选 `--compare-starts` 与 `--refine`。`nhp.analysis.harmonic_work` 给出各谐波和方向的有符号功，两项接触阶次实验同时核对逐阶和整周期平衡。

**复核** 已运行 `python -m unittest discover -s tests -p test_port_prediction.py -v` 及 `test_contact_cycle.py`、`test_receptance.py`、`test_contact_harmonics.py`，覆盖复数激励、相移、奇异切线、两种微分、接触极限、参照失败与单阶功抵消。本机对两种尺寸的双向链做阶次和预载对照，并用独立的相位步进核验给定轨道上的摩擦功。单阶功允许为负，低阶方程达标、试探残差缩小或初值一致都不能单独证明耗散收敛。应再校正更高阶并检验分支。

- [0650d09](https://github.com/tianshao1992/nhp/commit/0650d09e8f9f186c9b64a85cdaf82f5955147f57) Separate work transferred across contact harmonics and verify balance at each order
- [0c05542](https://github.com/tianshao1992/nhp/commit/0c05542270d3c6cdaba877bdd0cdb2e0c6730c7e) Reuse one port tangent factor for optional defect correction during harmonic enrichment
- [f0e676b](https://github.com/tianshao1992/nhp/commit/f0e676b8d364a0a954e6a170881cd121f9436148) Compare contact work forecasts with independently corrected orders and alternate initial states
- [6096de5](https://github.com/tianshao1992/nhp/commit/6096de5bd6a25b8dbf04651b9b26aa9cfe381763) Probe omitted contact harmonics with frozen forces and one coupled port tangent

## 2026-12-27 · Schur 局部缓存与大刚度下的平衡复核

**影响** [SchurPCG](docs/fem.md) 的 `cache_bytes` 限制已缓存局部凝聚块的常驻字节，默认零，内部因子仍用于载荷凝聚和位移恢复。[梁和气藏对照](research/sparse_solvers/README.md)支持 `--cache-kib` 与 `--probe`，气藏载荷按列生成，和此前连续抽样只保证首列相同。`PCG`、`block_pcg` 和 `SchurPCG` 在对角项提示大数相消时补偿原方程残差，重启时独立求修正量，位移停滞且残差超限会报告未收敛。可以主动调用 `nhp.fem.accurate_residual` 复核实 CSR。`spring_balance` 分开验收绝对位移和独立内力，并给出该开链上双精度位移的残差下界。

**复核** 已运行 `python -m unittest discover -s tests -p test_residual.py -v` 及 `test_schur.py`、`test_*pcg*.py`、`test_multigrid.py`、`test_campaign.py`。本机对 H8 梁、固定外部位移的气藏主子块核对缓存预算、整次计时与双残差。用 `python -m research.sparse_solvers.spring_balance --maxiter 512` 检查弹簧内力，另检验下界的有理数计算、排序与穷举等价性。补偿触发指标不构成严格误差界。开链下界与独立内力解依赖模型结构，不能作为一般有限元或接触问题的收敛保证。

- [d9fae82](https://github.com/tianshao1992/nhp/commit/d9fae8287a0b393d455274fea18d2c0255ef7fd5) Bound the attainable equilibrium residual of rounded open-chain displacements
- [10d59ad](https://github.com/tianshao1992/nhp/commit/10d59ad5e5fc45f29773abae287aa886f22eb1b5) Guard stiff SPD equilibrium checks against cancellation and compare independent spring forces
- [f36376c](https://github.com/tianshao1992/nhp/commit/f36376cd04d63ff7473cc789bb2cd4bef90e607b) Cache selected local Schur corrections within a byte budget and benchmark matched loads

## 2026-12-27 · 弹性 AMG 最细层加法校正与多载荷复用

**影响** [实正定 PCG](docs/fem.md) 支持 `preconditioner="elastic-additive"`，用对角逆与半权粗层校正之和替代最细层的成对平滑，粗层仍用对称 V 循环。原乘法选项不变，循环只在本次调用内部复用临时数组。[梁和气藏邻域](research/sparse_solvers/README.md)的 `--additive` 增加三列、六列加法与单点 Jacobi 对照。气藏邻域支持 `--device cuda` 和 `--loads`，按固定列种子生成制造解，逐列共享一次建立的预条件器。

**复核** 已运行 `python -m unittest discover -s tests -p test_multigrid.py -v` 及 `test_reservoir.py`、`test_m3e_io.py`、`test_*pcg*.py`，检查多层显式公式、块输入保护、CPU 与 CUDA 的一致性及限步退出。本机已对 H8 梁和固定外部位移的气藏子块比较两种设备。应分开核对建层成本、累计步数、真实双残差和末端输出。每步减少两次最细层乘法不保证整次耗时缩短。未在完整气藏上建立数值层级。

- [f17e6fa](https://github.com/tianshao1992/nhp/commit/f17e6fae32a9c89155ae7cc4e97b51893f4259d2) Reuse reservoir hierarchies across matched load columns and verify the coarse V-cycle
- [a198653](https://github.com/tianshao1992/nhp/commit/a19865355b080c16cb351b7c32fc9b36177b6995) Reduce V-cycle workspace and compare additive fine-grid elasticity corrections

## 2026-12-27 · 摩擦接触的阶次检验与低阶初值

**影响** `nhp.analysis.contact_cycle` 由二维事件摩擦的局部复位移计算峰力、开离和滑移时间占比、周期功及截断力的均方根。法向峰力含预载。极窄接触下在事件区间内直接积分平方误差。`solve_receptance` 和 `ContactHarmonics.solve` 新增可选的 `seed_order`，复用已有柔度块求低阶解，补零后用全部激励校正目标阶。默认关闭，与 `initial` 互斥。

**复核** 已运行 `python -m unittest discover -s tests -p test_contact_cycle.py -v`、`test_receptance.py` 和 `test_contact_harmonics.py`。在[接触阶次实验](research/sparse_solvers/README.md)中用 `--compare-starts` 对照线性初值，用 `--seed-order 3` 独立初始化各目标阶。保留方程残差、周期能量平衡和物理量随阶次的变化应分别核对。合成链的最高阶仅作有限参照，低阶初值不能证明解的唯一性或动力稳定性。

- [dd97327](https://github.com/tianshao1992/nhp/commit/dd97327ba8806bcdc88dd1074a9aec2c1134c7a2) Seed high harmonic corrections from lower order port equations using existing response columns
- [76a4072](https://github.com/tianshao1992/nhp/commit/76a4072ca1f85da23dbef2b44155cc3e4d7ad821) Measure event traction peaks work and omitted force harmonics across independently solved orders

## 2026-12-27 · Schur 图分层、子域负载和整块分解对照

**影响** `nhp.fem.layer_partition` 从连通稀疏图选择完整的距离层，按原顶点顺序返回 `SchurPCG` 使用的标签。可选从首轮最远点重新分层。分区只近似均衡内部顶点数，不保证因子填充均衡。[气藏分区实验](research/sparse_solvers/README.md)新增界面主块预条件、节点块 PCG、内部与界面因子统计，以及采用同一对称策略的整块 SuperLU。原 H8 默认方法不变。

**复核** `python -m unittest discover -s tests -p test_schur.py -v` 核对跨分量连接、层数不足、显式 Schur 算子、两种预条件与多列右端。已在本机对固定外部位移的气藏邻域比较不同出发点、分区和载荷数。验收使用原始子块，分区成本计入冷启动，分解存储计数不等于进程内存。未分解完整气藏矩阵。

- [331a556](https://github.com/tianshao1992/nhp/commit/331a5564bb7795c2cdb62d42d1753519a53e5f05) Control for symmetric SuperLU settings in whole-block and subdomain comparisons
- [e56afe3](https://github.com/tianshao1992/nhp/commit/e56afe3163a1885e8ff2768b3320ff773a0a47a6) Partition connected graphs by complete distance layers and benchmark Schur solves on reservoir blocks

## 2026-12-27 · 三维气藏的节点聚合和固定边界对照

**影响** [气藏实验](research/sparse_solvers/README.md)新增原始矩阵首层块结构的符号预算，以及以完整 xyz 节点为单位抽取图邻域的对照。保留原始对角和选定节点的归档系数，按子块重建制造载荷。全图模式不进行数值构层，局部模式改变了边界条件，不能据此宣布原方程收敛。

**复核** `python -m unittest discover -s tests -p test_reservoir.py -v` 对照 PyAMG 实际首层存储，并检查整节点抽取、边界、预算与两种入口。已在本机核对原始图的符号计数，按三个种子和三档半径比较节点块 Jacobi、标量 V 循环与两种节点候选。总存储小计未包含工作数组与后续网格，不能替代峰值监测。

- [cdc9e51](https://github.com/tianshao1992/nhp/commit/cdc9e518f4e63187a9c6f173ee59f658f34ca340) Budget Guenda nodal aggregation symbolically and compare fixed exterior graph neighborhoods

## 2026-12-27 · 接触端口校正的同点复用与分阶段计时

**影响** `ContactHarmonics.solve` 和 `solve_receptance` 新增可选的 `timing_hook` 和 `reuse_state`。同点复用默认关闭，仅用于一次固定力律的 LM 求解。独立的全阶力平衡复核始终重新投影。原有响应列缓存可单独控制。

**复核** `test_receptance.py` 和 `test_contact_harmonics.py` 覆盖系数缓冲区原地更新、相邻浮点值、两种微分后端和重新计算接触反力。按[接触扫频对照](research/sparse_solvers/README.md)使用 `--compare-states --repeat 4` 轮换四种配置，加 `--profile` 单独定位耗时。嵌套计时不可重复相加。

- [628ca80](https://github.com/tianshao1992/nhp/commit/628ca808a717461afacab1dcec946939622d62e1) Profile full contact sweeps and reuse exact LM states within a single port solve

## 2026-12-27 · 分区界面的稀疏粗空间

**影响** `SchurPCG` 接受稀疏界面基，按子域选取实际支撑列，分批回代并复用缩放后的粗方程分解。稠密输入与默认对照方法保持原有路径。新增常驻基字节数、粗分解存储计数和可选的独立算子计时。局部支撑决定压缩效果。

**复核** `python -m unittest discover -s tests -p test_schur.py -v` 检查显式 Schur 对照、重叠支撑、双侧投影、尺度差异、分批回代和秩亏。用[分区实验](research/sparse_solvers/README.md)固定载荷与网格，比较相同分区的两种粗空间表示。常驻基字节数不代表进程峰值。

- [63ed80c](https://github.com/tianshao1992/nhp/commit/63ed80ca0ae1accec005243677a4ae8ed8376d62) Keep Schur interface modes sparse and restrict local backsolves to supported columns

## 2026-12-27 · H8 测点的伴随估计和残差修正

**影响** 新增独立的[伴随试验](research/sparse_solvers/README.md)，在相同正定刚度和测点下对比两档原方程容差、单独使用伴随响应与用原方程真残差修正测点。原位移场、求解器停止条件和双机验证入口均未变。

**复核** `python -m unittest discover -s tests -p test_adjoint.py -v` 检查非精确解的两个误差恒等式、转置残差、载荷复用与限步失败。用 `python -m research.sparse_solvers.adjoint --nx 64 --width 10` 逐路线检查求解和端点精度。只在算子与测点均不变时复用伴随列。

- [f53f69a](https://github.com/tianshao1992/nhp/commit/f53f69a9d6ad32878d243633fb84c717997a2c88) Compare reusable dual outputs with residual-corrected H8 sensor displacements

## 2026-12-27 · 残差和测点位移分别验收

**影响** `campaign` 记录测点检查行数、超限行数和最差相对误差。若有测点的算例丢失输出列，拒绝验收。测点警告与求解器残差判据分开，避免只按力平衡判断弱刚度方向的位移精度。原求解器的停止条件保持不变。

**复核** [双机计划](research/benchmarks/gpu_validation/README.md)新增 `cpu-tight` 与 `gpu-tight`。固定 23,232 自由度 H8 梁的矩阵、三列制造解与迭代预算，对照两档容差。通过 `test_campaign.py` 检查残差达标但输出超限、漏报和严格容差三种情况。

- [cecbff6](https://github.com/tianshao1992/nhp/commit/cecbff67a0084e6e71c26b3c6a9dd3f2853083fb) Flag sensor errors independently of force balance and add tighter paired H8 checks

## 2026-12-27 · 弹性多重网格、界面迭代与接触谐波复用

**影响** `PCG` 新增可选的 `elastic` 节点聚合，接受完整 xyz 自由度上的三列或六列候选。新接口 `SchurPCG` 复用子域分解并迭代求解界面，`ContactHarmonics` 在激励或接触参数变化时复用同频率响应列。后两项当前在 CPU 执行。SciPy 下限为 1.12，基准兼容 CuPy 的两种 CG 容差参数名。guenda11m 可单独校验归档候选，未将它们认作实测几何。原有默认预条件器保持不变。

**复核** 按[单卡复测计划](research/benchmarks/gpu_validation/README.md)固定同一个完整提交号。运行 `python -m unittest discover -s tests -v`，再用 `python -m research.sparse_solvers.campaign` 预览阶段。已在本机检查三列 H8 载荷、不同分区、接触缓存开关、自动微分、钢轨多载荷以及原始候选的完整性。复核正式行数、两种残差、端口误差和独立参考解。两台目标机的性能与原始千万阶刚度的多候选收敛性均待验证。仓库只随附代码、下载方式与测试方案。

- [e96d6a1](https://github.com/tianshao1992/nhp/commit/e96d6a1879fd09ec11ddac3dccbc59768d8a0393) Publish the RTX 3090 and A40 validation plan with accuracy, memory and handoff criteria
- [454931b](https://github.com/tianshao1992/nhp/commit/454931b3f749f0365df2c0329eae043c4edbb045) Pin single-stage sparse benchmarks and distinguish completed runs from measured convergence
- [e34d44f](https://github.com/tianshao1992/nhp/commit/e34d44f50fd8e1793cf3413c69cb1295849d5d86) Compare nodal elasticity AMG on CPU and CUDA and validate archived Guenda candidates
- [ccb86a5](https://github.com/tianshao1992/nhp/commit/ccb86a5dc8f934f96b1501b0968130e36f628257) Add subdomain Schur PCG and reusable contact harmonic responses with full-system checks

## 2026-12-26 · 千万自由度与稀疏求解预算

**影响** 新增 `block_pcg` 共享多列搜索空间，`PCG` 支持 `nodal3` 和按步观察递推残差。`box_solve` 与 `solve_layers` 分别用于可分离七点模板和等截面耦合系统。实正定 CSR 可先用 `pardiso_memory` 估算填充，再以 `pardiso64` 检查预算、复用分解。标准聚合直接读取最细层非零结构，PCG 内部已规整、无显式零的 CSR 可复用存储，需清理时仍复制。默认求解路径不变。M³E 大矩阵通过独立入口按需获取，文件和实测结果只保存在本机。

**复核** 已运行 `python -m unittest discover -s tests -v`、`ruff check` 与 `ruff format --check`。按[工业测试方案](research/benchmarks/industrial/README.md)和[结构化对照](research/sparse_solvers/README.md)核对双残差、制造解误差与多载荷时序。区分原生和派生算子、分析和分解、暂停与求解时间。限步或中止的记录不能用来推断达标速度。正定试验不覆盖不定或非 Hermitian 动刚度。

- [c57b7d9](https://github.com/tianshao1992/nhp/commit/c57b7d98339228f822551c4900443420b71c8e3c) Share the canonical PCG fine grid and avoid a redundant strength matrix during AMG setup
- [ef5b98a](https://github.com/tianshao1992/nhp/commit/ef5b98ab690725d0490bf586132b06173fc9b571) Separate long thermal-limited runs from fixed-budget elasticity preconditioner checks
- [c167a95](https://github.com/tianshao1992/nhp/commit/c167a95ef31033305cf2cb4a5c6ad6a2fafdeaa2) Document ten-million-equation protocols, memory gates and distinct block and structured solvers
- [48dbdc9](https://github.com/tianshao1992/nhp/commit/48dbdc97d1307f2501012b57d7a9c6fe05f99e88) Stream verified M3E operators and compare budgeted direct solves with residual-checked Krylov reuse
- [89b5c7a](https://github.com/tianshao1992/nhp/commit/89b5c7adc47c8937fee92b8bf88b55a466131033) Add nodal Jacobi for xyz displacements, PCG diagnostics and timed-run cooldowns
- [de0f4cb](https://github.com/tianshao1992/nhp/commit/de0f4cbe696f3b67ab6e30818ee4a50781ba5da8) Estimate symbolic storage and gate wide-index PARDISO factorization on an explicit memory budget
- [1c16e9b](https://github.com/tianshao1992/nhp/commit/1c16e9b58ec7008f154402f78a9c4c09e81be31e) Add rank-aware block PCG and compare structured direct solvers on coupled and three-dimensional ten-million-dof benchmarks

## 2026-12-26 · 迭代、分解与频响子空间复用

**影响** [稀疏线性求解](docs/fem.md)新增 `PCG`、`rigid_body_modes`、`pardiso_sequence`、`ShiftedKrylov` 和 `PortUpdate`。实正定迭代可选对称 V 循环和软模态校正，`amg` 为可选依赖。一般复动刚度可复用符号分析，固定载荷方向的移位矩阵族可共用一个复分解。少量局部线性弹簧可单独回代内力。均需显式选择。默认降阶和谐波平衡路径不变。

**复核** `python -m unittest discover -s tests -v` 在本地含 oneMKL、PyAMG、CUDA 和公开输入的环境通过 432 项，`ruff check`、`ruff format --check` 与离线页面构建通过。[小型验证](research/sparse_solvers/verification.py)覆盖解析弱模态、固支实体与增广方程。按[工业方案](research/benchmarks/industrial/README.md)实测三档钢轨和陀螺 63 频点。顺序扩基有残差达标但检测输出超差的点，另以两端优先的顺序复核。该策略不保证任意频带精度，不能直接推广到变化的接触切线。原始输入与结果均留在本地。

- [02ecaad](https://github.com/tianshao1992/nhp/commit/02ecaadd779cf71e7542fc241cc235f6cc7e501c) Explain solver assumptions and reproduce modal, port, rail and frequency-order checks without uploading inputs
- [b9eda29](https://github.com/tianshao1992/nhp/commit/b9eda29d9929153b9450efcfdd3bdbdaecd99c9b) Share a checked shifted Krylov basis across frequencies and verify elastic modes and spring reactions
- [ebd6628](https://github.com/tianshao1992/nhp/commit/ebd6628eb5bf47979f65e648aa43705e06a90e80) Add reusable CPU and CUDA PCG with balanced coarse modes, symmetric AMG and true residual checks
- [51d3e9c](https://github.com/tianshao1992/nhp/commit/51d3e9c78e1fcba177bb93d8c66918ebcbcb853a) Reuse PARDISO analysis across frequency and solve local spring sweeps with port flexibility

## 2026-12-26 · 工业算例下载与测试方案

**影响** [测试方案](research/benchmarks/industrial/README.md)列出公开来源、静态分组和动态核验方法。`industrial all --download` 只下载和校验，`all --verify` 离线读取，不启动求解。新缓存为 `research/benchmarks/industrial/inputs/`，可用 `NHP_INDUSTRIAL_DATA` 指定已有目录。旧缓存沿用原文件名复制即可。三个工业命令将每次运行写入 `research/sparse_solvers/results/runs/` 的独立子目录，静态表改为 `static.csv`。输入、输出与机器记录均留在本地。

**复核** 已按 SHA-256 核验全部输入，离线读取 15 个系统。按方案解析静态命令并核对配置与预热轮次。临时 MAT 和 ZIP 文件覆盖三类输入及复数响应与独立实块解的一致性。按方案运行工业、机床、陀螺的 19 项测试均通过。本轮未重跑大型硬件计时。

- [d897ba3](https://github.com/tianshao1992/nhp/commit/d897ba31f2a6e94b9a242aea65c24cff76440e2b) Preserve industrial input retrieval and reproducible test protocols without datasets

## 2026-12-26 · 公开工业线性系统与频响、传热验证

**影响** [工业算例](research/sparse_solvers/README.md#公开工业模型)增加可校验的 SuiteSparse、FEniCS Rail 和 MAX 机床输入。实正定系统区分原始载荷与制造解，另检查对角缩放残差和观测误差。陀螺复动刚度用逐频复分解对照静刚度预条件 GMRES。机床首小时的四个子结构分开保留因子或预条件器。未改变 NHP 库的默认求解流程。外部数据和试验表保留在本地。

**复核** 本地 `python -m unittest discover -s tests -v` 在含公开输入、oneMKL、PyAMG 及 CUDA 的环境通过 392 项。`ruff check` 与 `ruff format --check` 通过。[Linux 检查](https://github.com/tianshao1992/nhp/actions/runs/51949605867)通过。复算原始稀疏右端的选列、钢轨加密、结构制造解与陀螺检测电极的复响应。失效迭代保留在试验表，参考解同源时须另查独立后端。没有实机测量验证。

- [38e2807](https://github.com/tianshao1992/nhp/commit/38e2807fcd2a81ef019014c133bf120d538121f1) Benchmark public industrial systems, gyro harmonic response and coupled machine-tool heat transfer

## 2026-12-26 · 固定界面 PARDISO 与稀疏解法验证

**影响** [Craig–Bampton](docs/fem.md) 增加可选 `pardiso_threads`，指定正整数并配置 `MKL_RT` 后，实对称正定内部刚度使用 oneMKL LP64 单次分解。默认仍用 SuperLU，与 `cuda=True` 互斥。[稀疏求解器研究](research/sparse_solvers/README.md)单独比较 CG、Jacobi、AMG、CPU 与 GPU 直接法，包括量纲变化、弱模态激励、多右端及闭合罚弹簧的力恢复。研究中的 PCG 接口不用于非对称或不定系统。

**复核** 本地 `python -m unittest discover -s tests -v` 在含 oneMKL、CUDA、PyAMG 与网格的环境通过 379 项。[Linux 代码检查](https://github.com/tianshao1992/nhp/actions/runs/51919731290)通过。实测叶冠与整盘的固定界面方程并核对端口响应。规则网格用正弦变换对照。千万量级是标量未知量，仅测迭代法。回归测试单独检查残差达标而弱模态位移偏差仍大的情形。

- [2a04bef](https://github.com/tianshao1992/nhp/commit/2a04bef8f01e046259238acd197cb3d4805044a6) 增加稀疏矩阵族、PCG 与直接解法对照、罚刚度诊断及独立验收。
- [f5d791c](https://github.com/tianshao1992/nhp/commit/f5d791c7254c16ae47bbc718d59ec5f8b09a6457) 用可选 PARDISO 复用固定界面刚度分解，核对索引、线程、异常与资源释放。

## 2026-12-26 · 平坦换向处的摩擦解滑

**影响** 切向摩擦边界的速率出现高阶零点时，驻点可能在浮点运算中分裂，造成漏检解滑。两种微分路径现在都用可靠判号的端点包围换向，法向接触与间隙的判定保持原精度。退化事件处的相位与高阶导数仍需单独评估。

**复核** 一次 Linux 回归暴露五重零点漏检。本地改变相位原点复现后，用五个相位的独立分段积分同时检查解析及自动微分路径的力投影。`python -m unittest discover -s tests -v` 通过 362 项，并复算了完整扇区与 CPU、CUDA 辅助降阶的 12 组工况。

- [27bcaca](https://github.com/tianshao1992/nhp/commit/27bcaca422a51c260263e6c75d8bcf3b3f90a60f) 跳过切向速率中无法可靠判号的内部驻点，用独立积分核对相位平移后的牵引力。

## 2026-12-26 · 端口柔度求解与叶盘逐阶复核

**影响** 新增 [solve_receptance](nhp/harmonic/receptance.py)，用预计算的复柔度求定频接触平衡，支持解析切线与自动微分。采用余弦系数减去虚数单位乘正弦系数的约定，允许零柔度块，容差为位移绝对误差。[18 叶行波算例](docs/rotor_fem.md)在固定时间阶数下核验空间降阶，再单独增加时间谐波数。原有整环计时默认配置保留。

**复核** 本地 `python -m unittest discover -s tests -v` 通过 362 项。运行 `python -m research.cuda_fem.harmonics` 及带 `--cuda` 的版本，核对六个离散频点、两档摩擦系数下的位移、反力、开闭与滑移时长、功平衡，并比较四种采样网格。CUDA 只参与构造降阶基。完整扇区参照仍假设调谐同步行波，人工接头未经过实物验证。

- [4475cbc](https://github.com/tianshao1992/nhp/commit/4475cbccfc72aaa8569ab9db7a84a19aa22e1202) 比较完整扇区与整盘降阶的接触响应，隔离相位错位与谐波截断误差。
- [168ac77](https://github.com/tianshao1992/nhp/commit/168ac77ee13a340a58db0aa11121569b550437ea) 直接用复柔度块组装端口平衡，核对原方程与零柔度情形。

## 2026-12-26 · 自动检查与核心包依赖边界

**影响** [检查工作流](.github/workflows/quality.yml)在主分支推送及拉取请求上核对格式、包外导入、CPU 回归和文档。Ruff 拦截从 `nhp` 反向导入仓库算例或测试的代码。仅改本日志的提交还会核对完整历史。工作流只读仓库内容，不发布构建产物。

**复核** 本地 `ruff check` 和 `ruff format --check` 覆盖 304 个文件。刻意在核心包路径导入论文算例时触发 TID251，在测试路径可正常导入。隔离安装的 wheel 可独立导入。干净副本运行 358 项，25 项因外部网格或图册缺失而跳过。[首次 Linux 检查](https://github.com/tianshao1992/nhp/actions/runs/51912071706)通过 326 项、跳过 32 项，并构建 71 个离线页面。CUDA 和有网格的完整回归另在本地执行。

- [bcae564](https://github.com/tianshao1992/nhp/commit/bcae56461e3af4efdc1ed91f94f7429896361d4c) 增加持续检查，验证发行包及核心模块依赖方向。

## 2026-12-26 · 单次分解与接触事件复用

**影响** [Craig–Bampton](docs/fem.md) 的 CPU 和可选 CUDA 后端共用同一降阶流程。cuDSS 1.x 对静力块、惯性修正、模态逆作用只分解一次。内置事件摩擦的解析投影仅在局部系数、参数及相位完全一致时复用，按需生成采样时程。`aft.reuse_force` 单独统计命中。整周期符号界限无法排除擦边时保留原事件定位。AD 不复用解析切线。调用接口不变。

**复核** `python -m unittest discover -s tests -v` 本地 358 项全部通过。包括原位更新、近擦边、单列与多列切换、非正定报错和分解次数。与 `accb533` 对照，八叶盘三档预载 H7 的 315 个弧长点及 3 个峰的频率、端口系数、耗能和三态时长相同。对照 SuperLU 验证了 1,560 和 60,912 自由度模型的频率、模态子空间和端口响应。18 叶人工接头只检查 140 Hz 的降阶响应，尚未验证全频段非线性截断误差。

- [0eb407b](https://github.com/tianshao1992/nhp/commit/0eb407b560eed9c1a7afb36b1b7223fcfa0109de) 复用内部刚度因子，检查求解状态、显存作用域和单次分解。
- [b8d0199](https://github.com/tianshao1992/nhp/commit/b8d0199e58b27fbf1c8d822a897f4f2a1416b843) 复用相同 Jenkins 投影，按需重建时程，避免明确全开或全闭时求根。

## 2026-12-18 · 有限元装配与降阶的复核方法

**影响** [CUDA 有限元实验](research/cuda_fem/README.md)列出 `nhp.fem` 的装配和降阶入口，说明弱耦合修正方向与重根截断的检查方法。两份早期实验脚本未纳入版本库，现有研究命令均调用共享实现。本次未改变求解器。

**复核** 运行 `python -m unittest discover -s tests -p "test_fem*.py"`，32 项通过。小型四面体网格的新旧 Warp 装配一致。六自由度弱耦合测试中，现行实现保留两个独立修正方向，旧实现只保留一个。另检查了装配、降阶与整盘研究命令的帮助入口，未重测整盘性能。

- [d2ff0ee](https://github.com/tianshao1992/nhp/commit/d2ff0ee78a5660a802912d61e98fd47e661c605f) 补充装配和降阶接口、无需外部网格的复核命令，修正 Warp FEM 示例链接。

## 2026-12-18 · 孤立解算法讲义归入 Wang 等（2022）算例

**影响** 九页 PDF 讲义与[四自由度孤立环复算](papers/2022_cubic_isola/README.md)放在同一目录。保留第 9 页更新过的求解器说明，论文页提供[实验 08 的现行入口](docs/methods/08_cubic_isola.ipynb)。两个 Notebook 仅更新阅读链接。

**复核** 比对恢复文件与原件的 SHA-256，逐页渲染核对。运行 `python -m papers.build`、`python -m docs.build_guide` 和 `python -m docs.build_pages`，检查七处网页链接和两个 Notebook 的引用。仓库布局与离线网页测试共五项通过。

- [8457efc](https://github.com/tianshao1992/nhp/commit/8457efc9c606d78fe2884a91930904befdd5e337) 恢复并迁移孤立解讲义，更新论文索引、算法指南和配套实验的阅读入口。

## 2026-12-18 · 基础算例统一使用编号 Notebook

**影响** [01–14 基础算例](demo/basics/README.md)共用一套求解代码。原来的 `python -m demo.1_gap_1d` 改为 `python -m demo.basics.run 05`。单例导出默认用自动微分，`python -m demo.basics 05` 生成的图册默认用解析微分。批处理接受编号和历史算例名，输出仍按历史名称归档。具体参数见[导出与比较](docs/examples.md)。

**复核** 运行 `python -m unittest discover -s tests`，352 项通过。用解析后端分别运行旧脚本和全部 Notebook，逐组核对 19 幅图的 151 组数据，共 66,454 对坐标完全相同。另用 `python -m nhp.tools.Benchmark --demo 10 1_friction_1d_p` 核验编号去重与双后端计时。05 的高刚度算例分别检查了事件积分的完整扫频、均匀采样中断后的已收敛点和停止原因。两种配置的延拓步长不同。

- [6f0c0c8](https://github.com/tianshao1992/nhp/commit/6f0c0c88263af964fb341e72a5b05dae49ebd7bd) 移除 14 个重复脚本，单例导出和批处理改为运行相同的 Notebook 单元，更新追峰、计时、参考说明与测试。
- [a8314ca](https://github.com/tianshao1992/nhp/commit/a8314ca0d3e4ded08f74b10d1a08bf061e451388) 按力律和求解任务编号，给每本算例加入公式、参数、断言与作图，并和四本入门教程共用离线图册生成器。

## 2026-12-18 · 逐篇对照论文与叶冠替代算例

**影响** `examples/` 改为 [papers/](papers/README.md)，新增 [Wang 等四自由度孤立环](papers/2022_cubic_isola/README.md)。原 shroud 专题按图号拆入 20 篇文献，各自提供 `fem.py` 和 `comparison.csv`。八叶盘用于定性对照，原工业模型仍按输入可得性标注。[research/](research/README.md) 用于探索，成熟算例进入 demo，数值技巧从 docs/notebooks 迁至 [docs/methods](docs/methods/README.md)。

**复核** 运行 `python -m papers.2022_cubic_isola.run` 核对第 4.1 节多解区间及表 2 解数。复跑全部叶冠算例，拆分前后 40 份 CSV 和 24 张图逐字节一致。`python -m papers.fem --report` 从本地结果重建逐图页。19 篇可与原文图页并排查看，2022 年 ContaDyn 台架验证仅据全文缓存核对文字和图注。

- [b4a45fc](https://github.com/tianshao1992/nhp/commit/b4a45fca6238a3aa1997fe983ef66c74c22064ad) 按论文组织 31 条文献，拆分叶冠工况与观测量，提供逐篇运行及离线比较入口，保留共享模型与独立网格实验。

## 2026-12-18 · 提交后的 GitHub 同步

**影响** 本项目按仓库所有者授权，在每次本地提交后推送至 GitHub 同名分支并核验提交号。遇到分叉保留双方历史。

**复核** 已用 `git ls-remote origin refs/heads/main` 对照本地 `git rev-parse HEAD`。本次重排仅迁移已有基线，新增计算输出、原文页和第三方网格保留在本机。

- [b5c45b1](https://github.com/tianshao1992/nhp/commit/b5c45b1f8831c5a844d5450e27bb166dc71a33a4) 在项目协作约定中写明每次提交后的推送、范围检查和远端核验。

## 2026-12-18 · 更新历史与智能体读取

**影响** 人和智能体共用一份 Markdown。中英文首页和离线网页均可进入更新日志。历史记录根据 Git、源码和文档补录，未逐版本重跑历史实验。

**复核** `python -m docs.changelog --check` 核对 Git 记录，`python -m docs.changelog --json` 导出同一批条目。[日志测试](tests/test_changelog.py)覆盖漏记、重复、日期和纯日志提交，[网页测试](tests/test_pages.py)检查导航与源文链接。

- [e68db2e](https://github.com/tianshao1992/nhp/commit/e68db2ef3ba39597173c0239c432a79b3aca4a4c) 回溯此前 43 次提交，提供接口迁移表、离线阅读、JSON 导出和漏记检查，并在项目级 AGENTS.md 写明维护流程。

## 2026-12-18 · 求解器拆分与研究目录

**影响** 旧子模块的导入见页首的升级指南。多起点、消根和同伦可以提供新初值，仍需核验原始残差。一个收敛的根无法证明已找全所有解。

**复核** 运行 `python -m unittest discover -s tests -p "test_discovery.py"`，对照[分支判定与迁移说明](docs/architecture.md)和[研究入口](research/README.md)。

- [6d5f068](https://github.com/tianshao1992/nhp/commit/6d5f06851eeb5c5a11ab974aaa3d14eba69d85d5) 中英文首页列出四类求解任务，离线指南增加大刚度、分离解支和界面降阶三项研究。
- [3a55ded](https://github.com/tianshao1992/nhp/commit/3a55ded4bcb3d2089721961aaf8b3db7ebdda36b) 增加接触分支独立寻根、刚度递增、界面柔度误差研究，以及叶根和整盘数据读取与验证。
- [52bc968](https://github.com/tianshao1992/nhp/commit/52bc968e6b43c7bfa2273c91e417fe10b1b8acbf) 将局部求解、多解发现、延拓、响应分析分包，加入 Levenberg–Marquardt、消根、同伦与多起点工具，迁移调用方。

## 2026-12-18 · 教学、有限元计时与离线文档

**影响** 叶冠算例可独立选择装配后端和摩擦导数。固定网格扫预压时可复用模态。H8 重复装配的 10.03 倍加速，在包含模态和首次摩擦求解后为 1.46 倍，缓存后单次求解约 22 ms。模态迭代和非线性校正仍在 CPU。

**复核** [计时条件与误差](research/benchmarks/README.md)给出硬件、重复次数和复算命令。运行 `python -m demo.tutorials` 后可在[入门教程](demo/tutorials/README.md)核对数值。

- [65f1377](https://github.com/tianshao1992/nhp/commit/65f1377704ac042ff2f0e0da6061263d72244dfb) 教程网页优先打开已执行的本地版本，Markdown 保留可编辑的 Notebook 链接。
- [7bddf1d](https://github.com/tianshao1992/nhp/commit/7bddf1dcc444dd59f9484596b64b887efa9c6f49) 分开列出 T4、H8 装配、线性响应、降阶与摩擦计算的耗时，补充三种装配方式的使用说明。
- [e1931dc](https://github.com/tianshao1992/nhp/commit/e1931dc6d566b258434b01cdf4fd4505f71bc410) 为 Markdown 生成同目录 HTML，公式使用原生 MathML，保护已有独立网页。
- [70881f0](https://github.com/tianshao1992/nhp/commit/70881f0032f5d6f0f7cac06af22fc39e3858cc30) 叶冠摩擦实验在 2800 Hz 对照三个预压和两个谐波阶数，比较完整系数、接触状态、耗能及回代功差。
- [809ec4e](https://github.com/tianshao1992/nhp/commit/809ec4e5be1cfb90d5e15b4c281fed5f5e9177f5) 增加立方振子、刚性间隙、摩擦分离和两自由度追峰四本入门教程，运行结果单独保存。
- [1a97392](https://github.com/tianshao1992/nhp/commit/1a973925eddd6be6c9fdb0eb5e83011d78b79216) 分别计时单元装配、周期约束、受迫响应和 Craig–Bampton 降阶，预热与重复测量分开。
- [817e898](https://github.com/tianshao1992/nhp/commit/817e898e94c376685ce285573ffd41612d82c188) 复用周期映射、NDCSI4 网格与双切向 Jenkins 接触，论文算例可独立于研究脚本加载。
- [3b3ce8e](https://github.com/tianshao1992/nhp/commit/3b3ce8e11167b6cc4b8db8bf4fb2d27548f74b3b) 统一 T4 和 C3D8 装配入口，支持 scikit-fem、Warp CPU 和 Warp CUDA，返回双精度主机 CSR。
- [2ac31ce](https://github.com/tianshao1992/nhp/commit/2ac31cee39fad77b3fb8c34d125f0ba211c391ab) 将 Petrov 振子、打靶分段传递、闭合检验与 CSV 输出集中到 nhp。

## 2026-12-18 · 八叶盘叶冠摩擦与 Petrov 研究

**影响** 同一个公开八叶盘模型可按 20 篇论文的方法作定性对照。单接头、16 点分布接触和两模态打靶采用不同假设，两模态稳定区间只适用于对应子空间。

**复核** [叶冠专题](docs/disk_contact.md)列有模型、量纲和逐篇入口。运行 `python -m unittest discover -s tests -p "test_shroud*.py"`，缺少网格或已生成图册时部分检查会跳过。

- [77e280d](https://github.com/tianshao1992/nhp/commit/77e280da4f1d72e5b46dfa0cd2396b4ccacd8c21) 将专题扩展至 20 篇，在同一本 Notebook 中串联逐篇计算和结果阅读。
- [a7dbcd1](https://github.com/tianshao1992/nhp/commit/a7dbcd1d5b38621fa2be5c4c345da46e6e742bc9) 用事件打靶检查自主极限环与导数，分开研究负阻尼自激和外力驱动。
- [2d4d598](https://github.com/tianshao1992/nhp/commit/2d4d5980c9603a8cbfca0b2b0c8fd9ad83f72cd8) 枚举八个接头中四高四低的预载排列，按旋转等价类比较最不利响应。
- [0daa075](https://github.com/tianshao1992/nhp/commit/0daa075ac8a2b7a5d4138bd1ad6566caf01df867) 首次串联 18 篇方法对照，加入叶冠 Notebook 和可离线阅读的图册。
- [2903977](https://github.com/tianshao1992/nhp/commit/2903977325eab7278b17fecec8514654ff4b34ec) 每次改变谐波或模态截断后重新寻优，分别评估最小峰高和最优预载的变化。
- [5ea31e2](https://github.com/tianshao1992/nhp/commit/5ea31e2bfc48ec32269db74358f689df80246e9a) 对比摩擦系数、预压和激励对峰值、折点、灵敏度、耗能与首次分离的影响。
- [1298960](https://github.com/tianshao1992/nhp/commit/12989605b16686073eab94be1a1968f88b03cc82) 用奇次谐波和 24 模态谐波平衡结果检查交替分离的打靶轨道。
- [e3fa4ea](https://github.com/tianshao1992/nhp/commit/e3fa4eaec362f8fb203dec8b432b6ac3e0d46ce3) 扩展到八接头参数差异，分析逐叶灵敏度与接触不确定性。
- [993c542](https://github.com/tianshao1992/nhp/commit/993c542b23b78693d752888414685316599f1641) 追踪交替分离轨道、Floquet 乘子及其灵敏度和折叠边界。
- [94d048d](https://github.com/tianshao1992/nhp/commit/94d048d221edb553ed472b2a8bdcd5bb7b14eb55) 用 16 个面积加权节点对计算局部张开与双切向滑移，检查面平均模型遗漏的局部分离。
- [1f20800](https://github.com/tianshao1992/nhp/commit/1f20800f237140c7becfc535a195985d65fcf82e) 按各次谐波的节径凝聚叶冠柔度，计算调谐行波响应和受迫共振峰。
- [d309261](https://github.com/tianshao1992/nhp/commit/d309261197812d4268195ca5f341c2948e66532b) 校验 H8 扇区的几何配对、虚功及叶冠开放和刚接两种极限频谱。

## 2026-12-18 · 谐波离散与有限元基础

**影响** 定频解可以独立做截断误差检查。时间配点适用于无记忆采样力。带粘滑历史的摩擦继续使用相应的力元。有限元装配和 CUDA 降阶按需安装。

**复核** 运行 `python -m demo.harmonic_methods` 观察[混叠和增阶](docs/harmonic.md)。[整盘基准](docs/rotor_fem.md)说明如何用节径解检查 60,912 自由度模型的降阶误差。

- [59f2c77](https://github.com/tianshao1992/nhp/commit/59f2c77e684e9809a2d71c76df5e982b9e4c3ec5) 离线指南补入谐波增阶和叶盘性能实验。
- [ff3e3d7](https://github.com/tianshao1992/nhp/commit/ff3e3d738cb55759dbd84d7ccf5f86f8fb500aba) 将 Academic Rotor 的 18 个扇区拼成整盘，对比保留端口的响应。相邻摩擦连接采用人为设定的参数。
- [54dd954](https://github.com/tianshao1992/nhp/commit/54dd95474b515569da89fc801168591b98a847ac) 在同一四面体扇区对比 scikit-fem、专用 NumPy 和 Warp 装配。
- [468cf93](https://github.com/tianshao1992/nhp/commit/468cf934039a076d82bd36da75670c82fb018613) 增加同阶改变采样数、在同一状态比较导数及逐级增阶的演示。
- [5470f5e](https://github.com/tianshao1992/nhp/commit/5470f5e470f3c6fb4b67e8a0023ae13460c0344a) 增加固定界面 Craig–Bampton 降阶与惯性修正，可选 cuDSS 稀疏求解。
- [17df2a9](https://github.com/tianshao1992/nhp/commit/17df2a9e368f19414078b61ed28fcc3630ae814a) 增加 T4 单元的一致质量与线弹性刚度装配，可选 scikit-fem 或 Warp CUDA。
- [04390d6](https://github.com/tianshao1992/nhp/commit/04390d6e48e984e7eb303af2f4c39ee51afe6c48) 增加奇数相位网格的 TimeCollocation，可将时域位移转换为 Fourier 系数。
- [b35bf49](https://github.com/tianshao1992/nhp/commit/b35bf492282373fa1b4fdae61bc884e111d0bcaf) 增加 AdaptiveHB，在定频下逐级增阶并记录截断变化，调用者应检查 `converged`。
- [dcc5fdf](https://github.com/tianshao1992/nhp/commit/dcc5fdf5d9025150393d5e50b1673f0d43742809) 将物理矩阵、线性算子、Fourier 变换、平衡与导数拆入 nhp.harmonic，保留实系数顺序。
- [8ccda67](https://github.com/tianshao1992/nhp/commit/8ccda675d7a9392a547833e743f81a91a0676074) Notebook 通过 nhp 包入口定位仓库，降低对具体模块文件名的依赖。

## 2026-12-17 · 孤立环、共振追踪与输入变更

**影响** 原来的 40 自由度示例因缺原始矩阵已移除。二维转子碰摩和 Petrov 摩擦分离仍可独立运行。主支扫频可能漏掉不相连的解，峰值还要核对折返与开闭状态。

**复核** [四质量孤立环](docs/cubic_isola.md)在 70 Hz 有三个周期解，其中两个位于孤立环上。[接触扫参](docs/showcase.md)给出全分离与全粘的线性极限。[宽频实验](docs/contact_wide.md)另列双分离区间。

- [4905eca](https://github.com/tianshao1992/nhp/commit/4905ecad310c00661e89faafcaad746f45361601) 对单个立方弹簧做单谐波凝聚寻根，从主支遗漏的根延拓闭环，并以高阶多起点复核。
- [9656b63](https://github.com/tianshao1992/nhp/commit/9656b6351815341369d01cfa53d5c2eb409d0bbd) 有符号预载扩至 −1200 至 4000 共 102 档，覆盖全分离与全粘，近折点用局部弧长校正峰值。
- [e003a80](https://github.com/tianshao1992/nhp/commit/e003a80b1b9b6893cceca66f7d6d00436e20533f) 保持 5.3–12.4 rad/s 的频窗，扩大预载、摩擦系数、切向及法向刚度的扫描和峰值追踪范围。
- [4a9731e](https://github.com/tianshao1992/nhp/commit/4a9731ef0762f8a0bbda4eef567321d1e8719bcc) 在独立宽频实验中核对峰值交换和稳定性，定位一个周期内发生两次分离的区间。
- [b38075c](https://github.com/tianshao1992/nhp/commit/b38075c51e3bb0ef596cbc4f9b65fabe0b0f8f68) 移除缺少输入的 40 自由度转子示例和专用加载器，保留 RotorModel 与二维示例。
- [07d12bd](https://github.com/tianshao1992/nhp/commit/07d12bdbc2c8b55043feccbedb6179e165b10e71) 当时将 40 自由度转子示例和基准统一指向 matlab.mat。该入口已在下一次更新移除。
- [1639496](https://github.com/tianshao1992/nhp/commit/1639496c0d8a59642f6d4b4584956f7733a75685) 用 Petrov 两方向接触模型追峰，稳定性和灵敏度计算保留粘着记忆，并用时域打靶核对。
- [63aa0d1](https://github.com/tianshao1992/nhp/commit/63aa0d1bdbcf81a8d495d665f6be67197d511d56) 增加二维转子碰摩、三自由度高刚度限位及折返支灵敏度和稳定性示例。
- [f86f7e6](https://github.com/tianshao1992/nhp/commit/f86f7e688707ac3843e98fdb701643d97b65edf4) 首次纳入事件积分谐波平衡、PyTorch 自动微分与解析导数对照、Petrov 论文复算和有限元矩阵接口。
