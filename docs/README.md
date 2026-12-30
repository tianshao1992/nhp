# 从两块质量到一条非线性频响

[交互研习室](academy/index.html) · [学习路线与研究作业](academy/index.html#about) · [代码地图](academy/index.html#map) · [逐例教学](academy/index.html#cases) · [复算与版本](academy/README.md)

[主页](../README.md) · [更新日志](../CHANGELOG.md) · [算例导航](../demo/README.md) · [有限元计时](../research/benchmarks/README.md) · [三个进阶算例](showcase.md) · [宽域寻峰与双分离](contact_wide.md) · [立方弹簧的孤立环](cubic_isola.md) · [可运行脚本](../demo/workflow.py) · [数值实验](methods/README.md) · [离线图文版](guide.html)

[最优预压的偏差从哪里来](constant_preload.md) · [独立分段传播与时域复核](../papers/2006_direct_resonance/optimal_preload.py)

[同阶解与带外力的定量对照](stop_balance.md) · [复算程序](../demo/stop_balance.py)

[极短接触弧的反力与导数](short_arc.md) · [可复算脚本](../demo/gap_short_arc.py)

**限位弹簧加硬后，第一块质量的共振会往哪里移动？** 先做一次两自由度扫频，再用相同的模型校正峰频。理解这条路径后，就能把外载换成不平衡力，或把间隙弹簧换成摩擦元件。

## 1　把示意图写成矩阵

![两个单位质量、耦合弹簧、单侧限位和简谐外载](figures/gap_model.svg)

两块单位质量的接地刚度分别为 36 和 76。耦合弹簧伸长时对两块质量施加等大反向的力，所以刚度 4 同时出现在对角与非对角项中。第一块质量向右超过间隙 $g=1$ 后，额外的限位弹簧才开始作用。

$$
\begin{bmatrix}1&0\\0&1\end{bmatrix}\ddot x+
\begin{bmatrix}0.4&0\\0&0.6\end{bmatrix}\dot x+
\begin{bmatrix}40&-4\\-4&80\end{bmatrix}x+
\begin{bmatrix}k[x_1-g]_+\\0\end{bmatrix}
=\begin{bmatrix}10\sin(\omega t)\\0\end{bmatrix}.
$$

| 图中物理量 | 代码中的位置 | 初次建模要检查的细节 |
|---|---|---|
| 两块质量的线性连接 | `Model(K=..., C=..., M=...)` | 非线性限位的 $k$ 单独进入力元，避免重复计入 $K$ |
| 第一块质量的正弦激励 | `HarmonicLoad((0,), sine=10)` | Python 的自由度 0 对应图中 $x_1$ |
| 接触力 | `Gap((0,), g=1, k=2, integration="event")` | `g` 是间隙，`k` 是接触后的斜率 |
| Fourier 表示 | `HBConfig(3, 256, "analytic")` | 保留直流和前三阶，256 个相位点用于时程重构 |

在仓库根目录运行下列代码，`build` 和命令行示例使用同一个装配过程。

```python
from demo.workflow import build
from nhp import FrequencySweep, PeakTrack

problem = build("analytic")
sweep = FrequencySweep(4, 8, arc_len=0.15, endpoints=True)
curve = sweep.solve(problem)
assert curve.failure is None, curve.failure

a1 = curve.harmonic_amplitude(dof=0, harmonic=1)
i = a1.argmax()
print("扫频点数", len(a1), "离散最大值", a1[i])
```

## 2　看懂峰频和幅值

![耦合系统的基频响应与改变间隙、刚度后的局部峰](../demo/results/reference/workflow.png)

**先读左图。** 蓝线是受激质量的基频幅值，橙线是另一质量的基频幅值。两者在同一频带响应，并不意味着运动幅值相同。`curve.values` 保留延拓顺序。遇到频率折返时，按频率排序会把不同支上的点错误连线。

**再读右图。** 蓝线和橙线的间隙相同，改变的是限位弹簧刚度。取它们各自的峰，沿 $k$ 连起来得到虚线。绿色和红色曲线对应更大的间隙，是另外一对独立工况。

```python
track = PeakTrack("k", start=2, stop=4, frequency=curve.values[i], arc_len=0.5)
points = track.solve(problem, coefficients=curve.coefficients[i])
for p in (points[0], points[-1]):
    print(p.parameter, float(p.frequency), p.amplitude)
```

在这条局部支上，峰频增加 **0.049743 rad/s**，基频峰值降低约 **0.84%**。要核对自己的计算，可比较[解析结果](../demo/results/reference/peaks.csv)和[自动微分结果](../demo/results/reference/peaks_ad.csv)。改变 `build("ad")` 后要重做扫频与校正。

| 问题 | 该读哪个量 |
|---|---|
| 某阶谐波幅值有多大？ | `curve.harmonic_amplitude(dof=0, harmonic=1)` 从余弦、正弦系数求模 |
| 力元局部运动的最大绝对位移？ | `curve.amplitude` 给出采样相位上的最大绝对值 |
| 全周期最大正位移在什么频率达到峰值？ | `PeakSearch(..., harmonic=None)` 细化波形相位，再对频率求极大 |

## 3　怎样判断接触算准了？

![一段落在相邻采样点之间的短接触，及其平均力](figures/contact_window.png)

换到[高刚度间隙实验](methods/01_gap_integration.ipynb)，单周期内的接触区间只有约 $0.002809$ rad。1024 点的相位间距约 $0.006136$ rad，两个相邻样本把这段接触夹在中间。固定相同的 Fourier 系数，均匀采样得到零平均力，事件积分得到 0.295282。Newton 的残差只衡量当前离散方程。

1. **核对积分。** 保持 `q` 与微分后端不变，对照 `aft` 和 `event` 的平均力、力系数与接触时长。
2. **核对导数。** 保持积分规则不变，对照 `analytic` 和 `ad`。再用闭式解、单侧扰动或独立积分验证。两套实现如果共用错误的接触区间，也可能相互吻合。
3. **核对截断。** 增加保留的谐波阶数，重新求解。观察峰频、接触力和接触窗是否同时趋于稳定。[定频对照](harmonic.md)用同一个振子分别检查配点混叠、两种微分和自动增阶。
4. **核对多解。** [摩擦接触的多解与选阶](contact_discovery.md)在同一条刚度路径上比较只取第一根和保留回程根，再用相同的升阶历史比较三种停止条件。[动手实验 09](methods/09_contact_discovery.ipynb)不需要时域初值。
5. **判断何时继续升阶。** [接触分离的数值对照](contact_survey.md)从[遗漏高阶共振](methods/10_omitted_resonance.ipynb)讲到[峰顶移动](methods/11_contact_turns.ipynb)，最后用[自由事件积分与返回矩阵](methods/12_event_replay.ipynb)独立复核。
6. **接近掠碰时，高阶解值得算吗？** [实验 13](methods/13_contact_krylov.ipynb)只切换驻点余量检查，观察第五次接触何时出现。[方法与计时](contact_krylov.md)说明如何用解析方向导数和 FFT 卷积降低升阶代价，并给出单侧、双侧限位的端口求解和索引验收示例。
7. **折返值怎么求导？** [实验 14](methods/14_turn_sensitivity.ipynb)以一个伴随方程同时计算预载、切向刚度与摩擦系数的对数灵敏度，再用邻点差分和时域解复算。
8. **稳定性发生变化后，真的存在两周期解吗？** [实验 15](methods/15_contact_family.ipynb)从三条单周期解出发，在时域和谐波域分别观察周期交替。[计算细节与反例](contact_family.md)说明如何排除简单重复。
9. **刚度给定后，为什么有时越升阶越难求？** [高阶折返](contact_limits.md)展示同一局部弧从两根到零根再到两根的变化。[实验 16](methods/16_contact_amplitude.ipynb)用奇次幅值追踪很弱的两周期响应。
10. **两次升阶都通过，还要继续算吗？** [跨阶与时域复核](contact_adaptive.md)用反例解释错误停阶，比较两种幅值校正器。[按已知模态扩展试探](contact_survey.md)对照 39 组停阶判据。[实验 17](methods/17_contact_adaptive.ipynb)把相邻周期叠画后放大半差。
11. **全粘的判断可靠吗？** [实验 18](methods/18_shroud_stick.ipynb)找出采样点之间的微滑。[叶冠分区与全阶核查](shroud_patches.md)把判据用于最多 256 对节点的八叶盘。
12. **滑块记忆如何求导？** [双切向解析切线](jenkins_tangent.md)从初始切力的周期闭合条件求雅可比，分开验证摩擦功、预载偏导与滑移判据，并用四步圆周解核查微小切力下的错误收敛。
13. **怎样只解一次转置系统就得到多个灵敏度？** [分布接触与伴随](distributed_balance.md)从三个实坐标的局部块构造全局算子，推导移动采样网格带来的秩一项，核对相消后的锁相角与牛顿验收，比较按需计算参数列与复用反力伴随的成本，并用单点算例核对柔度快照和大预载下的真实残差。
14. **闭合残差很小，横向切力就正确吗？** [双圆盘几何初值](jenkins_closure.md)解释弱收缩时的伪切力，逐个采样点验证几何初值，再重放整个周期。
15. **三个共振峰，还是一次时间离散误差？** [实验 19](methods/19_sampling_phase.ipynb)以分段解析基准分辨伪峰，再对照[双切向峰值、灵敏度和全阶回代](shroud_peaks.md)。
16. **扫频遇到折返以后怎么办？** [相位延拓](shroud_branches.md)从一条低幅解连续穿过两处折点，寻找同频的另外两条解。
17. **对称激振一定只产生对称响应吗？** [整环扰动分块](shroud_bloch.md)找出只看 EO4 漏掉的失稳，[不对称轨道](shroud_symmetry.md)用独立时域积分检验吸引性。两项均限于法向模型。
18. **时间步加倍后，摩擦功为什么反而离参考值更远？** [连续时间参考](jenkins_reference.md)在相同位移下分开计算轨道演化和 Fourier 投影的误差。
19. **脱离时摩擦半径降到零，重接触从哪个方向起滑？** [闭合弧与端点处理](jenkins_open.md)比较增压速率与切向速度，再用[反向滑移的独立解](jenkins_open_tangent.md)检查切线误差。
20. **振幅对了，刚度灵敏度就对吗？** 从[连续轨道的变分方程](jenkins_variation.md)到[重求峰值的三种误差](shroud_continuous.md)，用有限元回代和重新寻峰检查导数符号。
21. **哪一个频点开始失稳，哪一个频点只改变了接触状态？** [全阶重求与解支校正](shroud_full_symmetry.md)分辨相距 0.011 Hz 的擦边和折叠，再用[绕数](shroud_winding.md)统计法向模型的增长指数。
22. **滑移方向变化很快时，还能缩短积分时间吗？** [半角向量与角度积分](jenkins_half_angle.md)对照同一叶冠位移的接触力、周期功和计算耗时，保留强耗散、窄弧与短滑移的反例。
23. **网格加密后，失稳区和折叠区会同步变化吗？** [三个网格的稀疏校正](shroud_mesh_symmetry.md)分别追踪临界点、实增长乘子与非对称解的两处折叠。
24. **总预载相同，放在哪里有区别吗？** [实验 20](methods/20_pressure_peak.ipynb)从两个接触片算起，再到[八叶盘多参数峰值寻优](shroud_pressure.md)，解释为何固定频率会把峰高曲率的符号判反。
25. **有限元回代可以少算几列吗？** [端口方向校正](shroud_port_folds.md)用三个同频解共享的载荷方向检查折点与峰值。[静力 Krylov 投影](shroud_projected_winding.md)检查降阶后是否还数得清增长根。
26. **接头自身很快忘掉初值，整机就稳定吗？** [单周期记忆与结构反馈](jenkins_memory.md)给出一个七维反例。对于正压滑移，[周期传递与切线复用](jenkins_transfer.md)提供另一种计算同一周期响应的方法。
27. **差分和伴随都算出零，结果就可信吗？** [同频三根与两个折点的时间加密](shroud_branch_resolution.md)展示离散摩擦律如何漏掉整片叶冠的滑移，以及为何功的误差很小也会严重影响灵敏度。
28. **忽略入滑时间的变化会怎样？** [事件修正与射击法](jenkins_cycle.md)在同一叶冠周期运动上对比 Floquet 乘子，并用扰动重积分和 Newmark 法独立检查。
29. **试验台控制的是预载还是过盈？** [静态装配与动态重平衡](shroud_installation.md)对比两种刚度导数，解释刚性接触中的消减误差和零预载下仍需保留间隙的原因。
30. **刚度扫不动，是求解器失败还是解支折回？** [刚度方向的伪弧长](shroud_stiffness.md)把折点、时间离散误差与谐波截断误差分开。
31. **各个周期乘子都衰减，能量还会短时增加吗？** [整环八个波数与扰动能量](jenkins_ring.md)用独立的整环扰动、时域积分和谱配对检验暂态增长。
32. **低阶谐波平衡给出的三解区可靠吗？** [时域打靶和变分方程](normal_shooting.md)用独立的无摩擦极限检验两处折点和三处负实乘子穿越。
33. **位移不变，怎样减少高刚度反力回代误差？** [混合校正](mixed_reaction.md)保留同一牛顿步的位移和力增量，再分别检查平衡、力律和耗能。
34. **在分离前一瞬间才开始滑移怎么办？** [窄滑移弧的解析解](jenkins_open.md)检查端点判据、滑移积分和灵敏度的尾项，保留相位在双精度下无法分辨的失败例。
35. **八维投影为什么会漏掉弱失稳？** [临界预载附近的绕数复核](shroud_critical_winding.md)用稀疏复频率求解交叉检查，区分零个增长指数与尚未分辨。
36. **在哪个相位敲击，扰动最容易放大？** [速度扰动的相位优化](jenkins_impulse.md)从滑移段开始计算，比较扰动方向、模态数与压力反馈。
37. **摩擦会放大扰动吗？** [一周期的五项能量收支](jenkins_budget.md)分开核对阻尼、切力方向变化、滑移中的压力反馈和入滑瞬间的两项跳量。
38. **中心差分该在入滑时刻做吗？** [用两条扰动轨道检查切线](jenkins_jumps.md)，分别比较切换前、切换后和恰在名义时刻采样的结果。
39. **收敛到的解真要两个周期才重复吗？** [半频谐波与两点打靶](period_doubling.md)检验奇次系数、两段状态闭合及乘子，用同一刚度下的多解比较不同截断。
40. **静态没有压力的地方值得做公差分析吗？** [装配形状的伴随导数](fit_sensitivity.md)把压力和间隙的影响分开，检查不改变任何静态压力时的最不利微扰。
41. **四个激振周期才重复的解怎样跟踪？** [双向四周期打靶](period_four.md)用相移对齐排除重复解，并对比四分之一频率下谐波截断引起的稳定性误判。
42. **时间网格平移半步为什么影响稳定性？** [中央差分的冲量补偿](friction_replay.md)区分开闭步的切向增量与接触力冲量，用事件法复核周期映射。
43. **三条谐波初值收敛就能得到三个解吗？** [摩擦分离的事件射击](friction_shooting.md)用闭合时刻与物理状态识别重复轨道，核对极短滑移中的耗散。
44. **同一周期内闭合四次的两条解怎样相连？** [局部幅值延拓与稳定边界](friction_boundary.md)绕过刚度折点，用正负实乘子和独立差分核对两端。
45. **八个接头的预压不同，能否共用五组结构柔度？** [反向行波与阻尼](mistuning_transfer.md)比较八叶盘全阶分解次数、逐叶振幅与整环灵敏度，检验错用共轭转置的后果。
46. **叶片刚度不同时，如何识别最大振幅和控制叶片？** [整盘失谐与降阶](blade_mistuning.md)用 747,120 自由度的物理平衡验证附加刚度方向，并分开计时建基与扫频。
47. **峰值接近能否说明逐叶响应准确？** [旋转热预载与气动反馈](rotor_aerodynamics.md)分开核对试探切线、气动复刚度、非正规极点展开及厂商的四张频响图。
48. **还差的十几个百分点来自哪里？** [面压力与旋转失谐算子](rotor_transfer.md)在同一降阶基上切换压力传递、旋转软化和分量模态失谐，复核整带包络与固定频率的逐叶幅值。
49. **能靠一阶导数安排换叶吗？** [叶片换位与峰值灵敏度](rotor_peak.md)比较窄带凝聚、共振点的频移舍入误差、复方程自动微分与解析梯度，再用 209 对叶片的换位检验局部预测。
50. **同一频率上为什么有 27 组周期解？** [四条闭合路径和两个擦边窗口](shroud_loops.md)用 12,480 个自由度的八叶盘检验弧长、谐波截断和开闭分段对漏解的影响。[擦碰临界点](turning_phases.md)展示高阶位移过零分段可能遗漏的极值。
51. **折点两侧都可能失稳吗？** [打靶、擦边和永久粘着](../research/mistuning/contact_window.md)逐根比较事件顺序、分离时长、相位对齐后的接头位移和扰动谱。
52. **改动叶片材料后还要重算静平衡吗？** [热态重平衡与材料降阶基](rotor_material.md)比较 22 片叶的刚度定义、静力卷积、同阶换基和换位筛选。
53. **十万种叶序怎样筛选？** [批量凝聚和峰位插值](rotor_batch.md)对照 GPU 与单线程 CPU，说明低精度频率输入怎样核对，同一测点的多个候选峰怎样筛选和复核，给出主控叶片误判反例及计时。
54. **频率很接近，幅值为何仍有偏差？** [13 扇区航空燃机叶轮](impeller_response.md)比较两种叶冠约束与三种线性求解路径。
55. **升降速差就说明有非线性吗？** [五叶盘实测与瞬态扫频](diamond.md)比较 252 次过共振，核对应变片、编码器和两只叶尖探头。
56. **九个相角就够判断颤振吗？** [94 片末级动叶](lp350.md)对照原表、相位闭合、插值、假设失谐与短时增长。
57. **位移残差很小，力差为何超限？** [力坐标校正](reaction_refinement.md)用两组有量纲的判据和事件次序检查极硬接触。
58. **整环扫频能省掉多少次求解？** [残差压缩与逐叶寻峰](snapshots.md)用 902 个物理回代点、210 个热态排列和弱载荷反例检查精度。
59. **耗能最大就能使位移最小吗？** [叶轮惯量与支座预压](impeller_joint.md)对照正反行波复用、开离、滑移、全粘和两种求导方法。
60. **降低平均峰高能保护每片叶吗？** [48 叶台架和 18 叶输入检查](rig_measurements.md)逐个核对叶位、材料和频移。
61. **超大刚度下如何追踪接触状态？** [保持法向力的初值预测](impeller_stiffness.md)比较失败回退、H95 双解和力谱收敛。[反力与弧长截面](impeller_arc.md)给出解析折点、重建线性场后的反力校正和三根全场核验，[H97 零预压的另一条路径](impeller_h97.md)从线性场复算四个高刚度目标，并核对整环残差、功和接触力。[相邻阶往返](impeller_transfer.md)比较事件、压力峰和每周期耗能。[末阶柔度折返](impeller_order_arc.md)对比同一截断的三种接触历程。[负滑移裕量](impeller_slip.md)从二阶解析宽度追踪 H97 的短滑移。
62. **耗能算准了还会漏接触吗？** [已知位移的时域复核](contact_replay.md)用可手算的摩擦回线和 19 组高阶位移，对照均匀采样、切换二分和转向检查。

[移动端点与二阶导数](methods/07_event_derivatives.ipynb) · [七组标准对照](derivatives.md) · [高刚度残差检查](gap_1d_solver.md) · [下擦边的同频解与连续时间稳定性](lower_grazing.md) · [单周期与双周期的同频对照](grazing_double.md) · [四周期中的接触消失](grazing_four.md)

## 4　光滑峰与尖峰怎样分辨？

![二次谐波局部响应、左右斜率和新出现的反向滑移](figures/peak_corner.png)

在[周期分离算例](../papers/2006_direct_resonance/README.md)中，左图看见幅值抵达局部极大值，中图却显示 $d(A_2^2/2)/d\omega$ 从正跳到负。右图解释了变化的来源。频率仅略微增加，粘着段内就出现一小段反向滑移。

- 光滑峰用 `PeakTrack` 联立平衡和驻值方程，检验负曲率。
- 两侧斜率没有趋零时，用 `PeakSearch` 在候选点两侧重新求解，改变间距，核验响应和状态序列。窗口内未确认到峰时保留缺失记录。
- 如果频率本身折返，先沿伪弧长追踪，必要时改用相位截面。判断轨道稳定性还需另解扰动方程。

[两侧求峰实验](methods/06_nonsmooth_resonance.ipynb) · [频响、双侧限位、单谐波擦边积分与相位截面](algorithms.md) · [稳定性实验](methods/03_stability.ipynb)

## 继续探索

| 目的 | 文档与入口 |
|---|---|
| 选择求解方法或设计新的验证 | [四组算法与迁移](architecture.md) · [探索中的算例](../research/README.md) |
| 检查复用收益与求解精度 | [分层热源对称性、cuDSS 重分解、CUDA 补偿复核与终点换支](reuse_and_checks.md) · [逐点与分块扫频、测点验收](../research/sparse_solvers/README.md) · [GPU 与 CPU 分阶段选择](warp_distributed.md) |
| 找出扫频遗漏的孤立解 | [定频求根与闭环延拓](methods/08_cubic_isola.ipynb) · [论文图表对照](cubic_isola.md) |
| 从模型推到残差和灵敏度 | [基本理论](theory.md) · [割线探点的权重、解支核对与峰值尺度](algorithms.md) · [隐式求导](methods/02_sensitivity.ipynb) |
| 复算文献 | [逐篇索引](../papers/README.md) · [重建图册与跨版本复算](paper_atlas.md) · [叶冠有限元对照](disk_contact.md) · [大网格与三解核查](disk_refinement.md) · [Petrov 方法导读](petrov.md) · [开源实现对照](implementations.md) |
| Warp 求解与复核 | [常驻稀疏静力](warp_static.md) · [无矩阵 T4](warp_t4.md) · [单切向摩擦](warp_contact.md) · [双切向叶冠、逐点预载与伴随](warp_distributed.md) |
| 新增模型或接入有限元矩阵 | [架构](architecture.md) · [有限元接口、近共振接触、高阶惯性修正与固定界面残差验收](fem.md) · [2,011 万行矩阵的分批查找对照](csr_batches.md) · [块 PCG 的非零初值与双残差](block_warm_start.md) · [变载时整块复核或保留初值](load_reuse.md) · [双分量更新与 Warp 常驻稀疏乘法](compensated_csr.md) · [复动态刚度与接触脉冲交叉验收](merged_paths.md) · [14 本基础算例](../demo/basics/README.md) · [导出与批量对照](examples.md) |

## 离线阅读和更新

在项目根目录安装 `python -m pip install -e ".[notebooks]"`。运行 `python -m demo.tutorials` 生成带结果的入门练习，运行 `python -m docs.build_pages` 更新网站。后者只转换 Markdown，无需下载网格或执行求解器。

从根目录的 `README.html` 进入。每份 Markdown 都有同目录、同名的 HTML，目录入口为 `README.md` 和 `README.html`。公式使用浏览器原生 MathML，插图沿用相对路径。修改说明请编辑 Markdown，再运行生成命令。重新计算后的本地结果入口会出现在导航栏中。派生网页保留在本地，手写网页不会被覆盖。

克隆仓库后可直接在本地打开 `docs/guide.html` 阅读教学内容，或打开 `papers/index.html` 浏览论文结果。两份网页都使用本地公式和图。修改文档后，在装有 Pandoc 的环境中运行 `python docs/build_guide.py` 刷新教程，论文页面按[论文目录](../papers/README.md)中的说明重建。
