# 2018 · 稳定边界和双参数曲面

Petrov，[GT2018-76545](https://doi.org/10.1115/GT2018-76545) · [期刊版](https://doi.org/10.1115/1.4040850) · [作者稿](https://ndownloader.figshare.com/files/41167718) PDF 第 7–9 页，式 (37)，图 2–8。仓库根目录运行 `python -m papers.2018_instability_boundary.run`。

模型 $\ddot x+c\dot x+40x+f_n(x)=100\sin(\omega t)$。按论文保留 $h=0,\ldots,9$，频响用 nhp 弧长跟踪，Hill 谱实部最大值标记稳定性。共算 4470 个频响点。主图采用 [由稳定实部推断的阻尼](../2016_periodic_stability/README.md) $c=0.1\sqrt{40}$，另对印刷值 $0.1/\sqrt{40}$ 独立求尖点。

## 图 2–3 · 立方弹簧

令 $f_n=k_3x^3$。用单谐波估算初值，再在 H9 的奇次子空间解

$$
R(q,\omega,k_3)=0,\qquad Jv=0,\qquad v^\top v=1.
$$

以 $J=R_q$ 的左零模态 $u$ 加上尖点条件 $u^\top R_{qq}[v,v]=0$ 可同时求 $k_3$。这里只跟踪静态失稳，即存在 Floquet 乘子 $+1$。本例使用一系列增广方程求根，未实现原文跨尖点的单次通用延拓。

| 检查项 | 计算结果 | 文章对应 |
|---|---|---|
| 图 2 四条频响 | $k_3=0.02,1,10,100$ | 相同参数 |
| $k_3=100$ 的两折点 | 14.559007 和 37.389615 rad/s | 原文低支起点约 14.7 rad/s |
| 图示阻尼的尖点 | $k_3=0.01688454$，$\omega=6.894458$ rad/s | 原文约 0.02 |
| 印刷阻尼的尖点 | $k_3=2.06568\times10^{-7}$ | 和原图相差近五个数量级 |

## 图 4–7 · 间隙

图 4、5 固定 $g=10$，频响用 $k_g=40,400,800,1600,3200$。图 6、7 固定 $k_g=400$，频响用 $g=5,10,20$。主图采用连续接触 $f_n=k_g[x-g]_+$。以 H9 的两组折返邻点为初猜，独立采用分段精确流求边界。令 $T=2\pi/\omega$，$\Phi$ 是一周期的状态转移矩阵，$s$ 为目标最大实部。

$$
x(0)=g,\qquad x(t_c)=g,\qquad
(x(T),\dot x(T))=(g,\dot x(0)),\qquad
\det(\Phi-e^{sT}I)=0 .
$$

未知量为激振频率、初始激振相位、进入速度和接触时间。额外检查进出速度符号、两个区间内无多余切换、最大指数等于 $s$。此方法限于每周期接触一次、无擦边的分支。图 6、7 取 $s=-0.2,0,0.2$。边界取样到 $g=2.5$，未覆盖原图更小间隙处的回转。

$g=10,k_g=400$ 时，连续接触给出 6.997425 和 8.129779 rad/s，位移峰值 10.00978 和 22.48629。原文闭合力写作 $k_gx$，故另从连续力引入 $\gamma k_gg$ 跳变，$\gamma$ 从 0 增至 1。按事件面的扰动跳跃矩阵 $S=I+(f^+-f^-)n^\top/(n^\top f^-)$ 修正一周期映射，得到高支边界 9.031704 rad/s。两种力的差别显著，不能把图形相似当作已核定原始力律。

![频响、折点和目标稳定指数](results/fig02_07.png)

## 图 8 · 双参数曲面

在 $5\le g\le20$、$400\le k_g\le3200$ 的 $16\times22$ 网格上求高支零指数边界。采用规则网格便于检查和复算。论文的图 1 为参数路径示意，图 9 起涉及原有限元梁及叶片，未提供同一组离散矩阵。

![双参数边界](results/fig08.png)

[频响](results/responses.csv) · [立方折叠和尖点](results/cubic_boundaries.csv) · [间隙边界与力跳变](results/gap_boundaries.csv) · [曲面](results/surface.csv) · [计算脚本](run.py)

## 八叶盘叶冠扩展 · 追踪频率与预压平面上的失稳边界

图 11 标出三段失稳，图 12 展示 −1、共轭复数和 +1 穿越单位圆。图 13 比较时域积分与谐波平衡，图 14 展示用边界寻找孤立解。本例追踪交替分离解的 +1 折叠。

两模态、0.31 N 中间不稳定支在 3218.60–3246.81 Hz，两侧有共存的稳定响应。两条折叠线在约 (3212.15 Hz, 0.2302 N) 与 (3413.54 Hz, 6.0777 N) 会合。此图不排除其他空间波数、倍周期或孤立分支。

叶冠对照的页序按[带封面的作者稿](https://ndownloader.figshare.com/files/41167718)计，从 PDF 第一页开始。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

[另做 H7 折叠线与三解核验](../../docs/disk_refinement.md)可运行 `python -m papers.2018_instability_boundary.mesh_folds --split 1 2`。该扩展未计算全阶 Floquet 乘子。

在仓库根目录运行 `python -m papers.2018_instability_boundary.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。

## 拓展对照 · 不同的解为何会漏掉？

| 研究问题 | 接头模型 | 阅读与运行 |
|---|---|---|
| 定频求解只得到一根，另外两根在哪里？ | 逐节点法向和两个切向 | [相位延拓、两处折点及幅值峰](../../docs/shroud_branches.md) · `python -m papers.2018_instability_boundary.distributed_folds --split 1` |
| 只允许与激振同样的对称性，会漏掉哪种失稳？ | 每接头一个法向，按波数分块 | [横向 Floquet 乘子与边界](../../docs/shroud_bloch.md) · `python -m papers.2018_instability_boundary.bloch` |
| 哪一条不对称轨道能吸引扰动后的响应？ | 同一法向模型，整环独立积分 | [同周期分支与多周期复核](../../docs/shroud_symmetry.md) · `python -m papers.2018_instability_boundary.symmetry --capture --refine` |
| 擦边和折叠只相距 0.011 Hz，如何分别识别？ | 八个法向接头，全阶端口 | [切支、折叠和峰值](../../docs/shroud_full_symmetry.md) · 分别运行本篇 `full_symmetry` 与 `symmetry_arcs` 模块 |
| 只找正实乘子会漏掉哪些增长方向？ | 全部波数，有限谐波截断 | [Hill 矩阵与轮廓计数](../../docs/shroud_winding.md) · `python -m papers.2018_instability_boundary.winding` |
| 加密后，临界点与折叠间距同时收敛吗？ | 法向模型，1,560 至 29,880 自由度每扇区 | [网格迁移和稀疏校正](../../docs/shroud_mesh_symmetry.md) · `python -m papers.2018_instability_boundary.mesh_symmetry` |
| 端口列数增加，如何复核同频三解与折点？ | 逐节点双切向，最多 256 对 | [载荷和切线方向校正](../../docs/shroud_port_folds.md) · `python -m papers.2018_instability_boundary.port_folds --split 1 --compare all` |
| 频率已收敛，摩擦耗能和导数是否也可信？ | 同频三根和两个折点，16 对节点 | [时间加密与漏滑](../../docs/shroud_branch_resolution.md) · 分别运行本篇 `branch_resolution` 和 `work_sensitivity` 模块，加入 `--continuous` 复核 |
| 降阶误差会不会改变失稳计数？ | 法向，复频率柔度 | [静力 Krylov 与整步误差界](../../docs/shroud_projected_winding.md) · `python -m papers.2018_instability_boundary.projected_winding` |
| 离临界预压很近时，怎样独立核对增长根？ | 法向，29,880 自由度每扇区 | [临界点附近的漏判与直接括根](../../docs/shroud_critical_winding.md) · `python -m papers.2018_instability_boundary.critical_winding --order 15 31` |

法向模型着重对照图 11–13 所涉及的失稳边界、乘子和时域验证。它不含切向摩擦记忆，不能给第一行的三条解作稳定性判定。

## 双切向摩擦反馈与复乘子

运行 `python -m papers.2018_instability_boundary.jenkins_ring --audit`，将扰动扩展到全环，比较[长期衰减与单周期能量放大](../../docs/jenkins_ring.md)。这个算例要求接头保持正压力。

沿同一轨道改变速度扰动的初始相位，运行 `python -m papers.2018_instability_boundary.jenkins_impulse --audit`，对照[相位优化与非线性重放](../../docs/jenkins_impulse.md)。再运行 `python -m papers.2018_instability_boundary.jenkins_budget`，查看[能量收支](../../docs/jenkins_budget.md)，核对压力反馈及入滑投影各自的贡献。

用 `python -m papers.2018_instability_boundary.jenkins_jumps` 比较[有限扰动下的入滑时刻与能量跳量](../../docs/jenkins_jumps.md)，观察何时会改变接触状态序列。

在[八叶盘双切向粘滑算例](../../docs/jenkins_cycle.md)中，保留每两片重复的扰动，分析入滑时刻的变化怎样影响 Floquet 乘子。运行 `python -m papers.2018_instability_boundary.jenkins_modes --audit`。本例要求全程正压。

在[三自由度连续滑移算例](jenkins_feedback.py)中，保持名义解不变，单独冻结或恢复压力扰动对摩擦半径的作用。接头记忆每周期只剩约 1.55%，但恢复反馈后结构谱半径从 0.93595 升到 1.37566。改变刚度耦合还会出现一对复数乘子穿越单位圆。运行 `python -m papers.2018_instability_boundary.jenkins_feedback`，见[方程与独立时域检查](../../docs/jenkins_memory.md)。这是对稳定性判别的专门检验，参数独立于原文。
