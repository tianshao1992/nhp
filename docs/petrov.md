# Petrov 系列导读 · 从接触力到失稳边界

[首页](../README.md) · [逐篇计算与读图](../papers/index.html) · [30 条 Petrov 文献及其他论文](../papers/README.md) · [设计](architecture.md) · [基本理论](theory.md) · [数值实验](methods/README.md) · [矩阵接入](fem.md)

**先读哪几篇？** 想解决刚度增大后的发散，先看 2002 年的接触投影和 2010 年的界面柔度。求共振峰看 2006 年的增广方程。求参数导数时，先确定约束是固定频率、沿峰值轨迹还是沿失稳边界。三种问题都从同一条谐波平衡方程出发。

**从原文继续研究**　[大刚度与初值](../research/stiff_contact/README.md)固定事件积分，单独改变启动方式。[摩擦定频多解](../research/contact_branches/README.md)先按接触角求解，再与主支比较。[双接头降阶](../research/interface_reduction/README.md)检验柔度斜率对峰频的作用。这里的独立搜索和斜率修正是项目扩展。

**有限元对照**　目录中的 30 篇均有独立算例。[八叶盘](disk_contact.md)统一几何，不同研究问题采用不同材料、激励和接头假设。[五档加密](disk_refinement.md)只用于首峰、预压优化与多解核验。每篇的 `comparison.csv` 区分原图号、相似观测量和独立检验。合成信号不能用作台架精度的证据。

## 1　大刚度时，Newton 解的是哪一组方程？

写 $x(\theta)=H(\theta)q$，$\theta=\omega t$。单侧法向力为 $f_n=k_n[x-g]_+$。2002 年会议稿式 (18)–(22) 先求接触、分离、粘滑切换相位，再按状态分段积分。用 $\psi$ 表示含归一化系数的 Fourier 测试函数，$I_j$ 为闭合区间，得到

$$
F_n=\sum_j\int_{I_j}\psi\,k_n(Hq-g)\,d\theta,\qquad
\frac{\partial F_n}{\partial q}=\sum_j\int_{I_j}\psi\,k_nH\,d\theta .
$$

进入和退出接触处力为零，移动边界对这条一阶导数的贡献为零。摩擦粘着段还含历史常数 $c_j=f_t(\theta_j)-k_tx_t(\theta_j)$，必须传递起点的变化。横截事件 $G(\theta_j,q)=0$ 满足 $\theta_{j,q}=-G_q/G_\theta$。擦边时分母可能为零，要检查单侧扰动和状态序列。[事件切分](../nhp/forces/events.py)、[手推摩擦](../nhp/forces/analytic/friction.py)和[自动微分](../nhp/forces/auto/friction.py)对应这些步骤。把定位出的根接回 PyTorch 计算图是本项目的实现选择。

- **先固定波形，检查投影。** [间隙实验](methods/01_gap_integration.ipynb)里，$k_n=10^8$ 时 1024 个等距点漏过一次接触，事件法算出的平均力约为 0.295282。此时换更严格的 Newton 容差仍会解错离散问题。分段积分能直接处理短接触，足够密的采样也可逼近它。
- **再改变谐波阶数，检查波形。** 事件积分只准确投影当前截断波形。要分别核对直流、基频、周期最大绝对位移、峰力和接触时长。[摩擦实验](methods/05_friction_events.ipynb)还要核验摩擦力的周期闭合、每周期耗能及切线。
- **最后核对文献工况。** 式 (35) 的线性刚度为 40，图 3 有 $k_n=2.4\times10^6$，刚度比为 60,000。图 7 的迭代示例取 $k_n=120,\ g=5$，文中收敛阈值为 $10^{-8}$。这张图不能说明最大刚度下每个频点的迭代次数。式 (36) 的两自由度系统可额外检查法向和切向耦合，$M=I,\ C=0.4I,\ K=\mathrm{diag}(40,80)$，两方向均施加 $100\sin\theta$，$k_t=30,\ k_n=40,\ \mu=0.3,\ N_0=300$。比较前要明确预载是否已由静平衡抵消。

频域论文的[2003 年期刊版](https://doi.org/10.1115/1.1539868)的图 2–8 已按公开稿核对。以上式号取自本地会议稿。另一本地 2003 年会议稿讨论时域摩擦状态微分方程，$\tfrac{2}{\pi}\arctan(cv)$ 中的 $c$ 控制符号函数正则化，与法向刚度 $k_n$ 是两个参数。

## 2　给平衡方程增加什么条件？

令 $R(q,\omega,p)=A(\omega)q+F_N(q,p)-F_E(\omega)=0$，$J=R_q$。下表用本项目的动力刚度记号，部分原文用频响柔度写等价方程。下标表示偏导，沿解支的导数另行说明。

| 要回答的问题 | 计算方法 | 检验 |
| --- | --- | --- |
| 固定频率改变 $p$ 会怎样？ | $Jq_p=-R_p$，可对多个右端共用切线分解。二阶导再对整式求导。 | [灵敏度](../nhp/analysis/sensitivity.py)在规则分支上用同支重求解核验。折叠处改用弧长参数。 |
| 峰频随 $p$ 怎样变化？ | 设 $P$ 选取一对正余弦，$Jq_\omega=-R_\omega$。2006 年式 (10)–(11) 联立 $G=(R,(Pq)^TPq_\omega)=0$，再求 $G_{(q,\omega)}(q_p,\omega_p)^T=-G_p$。 | [直接寻峰](../nhp/analysis/resonance.py)要查曲率和两侧幅值。指定谐波驻值、时域最大值和频率折返各有不同条件。 |
| 这条周期解稳定吗？ | 令扰动为 $e^{\lambda t}u(\omega t)$，解 $D(\lambda)r=(B_0+\lambda B_1+\lambda^2 B_2)r=0$。乘子为 $\exp(2\pi\lambda/\omega)$。 | [Hill 谱](../nhp/analysis/stability.py)须剔除重复谱并做阶数核验。[实验 03](methods/03_stability.ipynb)另算一周期变分流。 |
| 失稳边界怎样移动？ | 对简单根，$\lambda_p=-l^H(D_p)r/(l^HD_\lambda r)$。$D_p$ 包含平衡轨道的变化。2018 年式 (16) 联立 $R=0$ 与 $\max_i\Re\lambda_i=\lambda_*$，取零得到边界。 | 跟踪同一模态，遇到重根或主导模态交替要重新判别。此处给出扩展方程，当前求解器只覆盖瞬时位移型力的 Hill 分析与简单根导数。 |

**摩擦的限制**　摩擦历史会随扰动改变。把周期稳态摩擦力对 Fourier 系数的导数直接作为瞬时刚度，可能漏掉内部状态。扩展时应在线性化的一周期返回映射中保留粘着参考位置、滑移和分离时的状态更新。Newton 成功收敛仅说明找到离散平衡点。

## 3　接入大型模型前，先校验局部柔度

令 $S$ 把结构位移映到接触相对位移。对已约束系统，第 $h$ 阶局部柔度为

$$
Y_h=S[K+i h\omega C-(h\omega)^2M]^{-1}S^T .
$$

只在需要的右端求解线性方程即可。2004 年的凝聚把非线性未知量集中到接触位置。2010 年的思路可以概括为 $Y(\nu)\approx Y(\nu_0)+Y_r(\nu)-Y_r(\nu_0)$，用高精度参考柔度修正截断模态和。存在刚体模态时，零频处可能无法定义参考柔度。实际选点要避开奇异频率。

[有限元接口](fem.md)提供稀疏矩阵与基底投影 $V^TMV$ 等操作。降阶后，接触取位移用 $SV$，回装力用 $(SV)^T$。验收时比较静态或参考频率柔度、工作频带柔度、全粘着极限和峰值。低阶固有频率吻合仍可能伴随局部接触柔度偏差。

## 4　逐篇索引与实现启示

文献范围按作者、论文主题和版本整理。会议稿与期刊扩展稿分别列出，另纳入两项与失谐相关的合著工作。

以下按主题列出全部 30 条相关记录。链接为论文，末列用 DOI 后缀链接到对应算例。按附件核对了索引中的方法、算例或结论段落。31 份全文索引覆盖 375 页。另以可获取的公开稿核查部分图表，详见各篇的原图来源和估读精度。索引可能丢失上标、根号和图线。论文版本与独立验证次数须分开计算，特别是 2008/09 峰值灵敏度与 2016/17 稳定性。

### 接触、凝聚和模型验证

| 年份与文献 | 方法或发现 → 对本库的启示 | 条目 |
| --- | --- | --- |
| 2002 [Petrov 与 Ewins · 解析摩擦元件](https://doi.org/10.1115/GT2002-30325) | 逐段求变法载接触力与切线 → 两者应共用事件序列。 | [GT2002-30325](../papers/2003_friction_interface/README.md) |
| 2003 [Petrov 与 Ewins · 时域摩擦](https://doi.org/10.1115/GT2003-38475) | 内部摩擦力满足刚性微分方程 → 独立时域复核须报告正则化尺度。 | [GT2003-38475](../papers/2003_time_domain_friction/README.md) |
| 2004 [Petrov 与 Ewins · 失谐与接触离散性](https://doi.org/10.1115/GT2004-53891) | FRF 凝聚至非线性作用位置 → 接触映射独立于结构规模。 | [GT2004-53891](../papers/2004_mistuned_contacts/README.md) |
| 2009 [Petrov · 含气流影响的失谐叶盘](https://doi.org/10.1115/GT2009-59634) | 分开计算气动特性与结构响应 → 频变附加算子需同时给频率导数。 | [GT2009-59634](../papers/2009_aeroelastic_forcing/README.md) |
| 2009 [Petrov 等 · 旋转试验对照](https://doi.org/10.1115/GT2009-59632) | CFD 激励与全尺寸试验贯通 → 保存激励阶次、测点和单位。 | [GT2009-59632](../papers/2009_rotating_rig/README.md) |
| 2010 [Petrov · 高精度降阶](https://doi.org/10.1115/GT2010-23295) | 参考 FRF 修正高阶截断误差 → 将接触点柔度列为降阶验收量。 | [GT2010-23295](../papers/2010_reduced_frf/README.md) |
| 2012 [Schwingshackl 等 · 摩擦参数测量](https://doi.org/10.1016/j.ymssp.2011.10.005) | 测得的摩擦系数、切向刚度用于验证试验台 → 标明实测值、估值与温度。 | [j.ymssp.2011.10.005](../papers/2012_friction_measurement/README.md) |
| 2018 [Chen 等 · 叶根微滑阻尼](https://doi.org/10.1115/GT2018-76546) | 时域计算显示模态阻尼随振幅和预载变化 → 单独检查滞回环耗能。 | [GT2018-76546](../papers/2018_microslip_damping/README.md) |
| 2019 [Petrov · 高能碰摩](https://doi.org/10.1115/GT2019-90628) | 预设滑动与振动叠加，并考虑温升反馈 → 区分背景相对速度与振动速度。 | [GT2019-90628](../papers/2019_high_energy_rubbing/README.md) |
| 2020 [Koscso 与 Petrov · 叶根建模](https://doi.org/10.1115/GT2020-15225) | 分析接触刚度、节点、模态与谐波截断 → 面刚度 MPa/mm 应先按接触面积换算。 | [GT2020-15225](../papers/2020_blade_root_joint/README.md) |
| 2022 [Koscso 等 · ContaDyn 验证](https://doi.org/10.1115/GT2022-82040) | 带缘板阻尼器的失谐算例低估叶间幅值离散性 → 同时比较均值和逐叶分布。 | [GT2022-82040](../papers/2022_contadyn_validation/README.md) |

### 延拓、灵敏度和寻优

| 年份与文献 | 方法或发现 → 对本库的启示 | 条目 |
| --- | --- | --- |
| 2001 [Petrov 与 Ewins · 最坏失谐](https://doi.org/10.1115/2001-GT-0292) | 最大响应所在叶片改变时梯度可跳跃 → 峰值记录保留测点身份。 | [2001-GT-0292](../papers/2001_worst_mistuning/README.md) |
| 2004 [Petrov · 直接参数分析](https://doi.org/10.1115/GT2004-53894) | 用摩擦系数、间隙或预载跟踪解 → 允许固定频率改变延拓参数。 | [GT2004-53894](../papers/2004_direct_parameters/README.md) |
| 2005 [Petrov · 受迫响应导数](https://doi.org/10.1115/GT2005-68935) | 复用 Newton 切线计算一、二阶导 → 对比扰动重求解并报告近似有效范围。 | [GT2005-68935](../papers/2005_response_sensitivity/README.md) |
| 2006 [Petrov · 直接求共振](https://doi.org/10.1115/GT2006-90147) | 频率作为未知量联立指定谐波驻值条件 → 分支采样最大点用于初值。 | [GT2006-90147](../papers/2006_direct_resonance/README.md) |
| 2007 [Petrov · 随机响应](https://doi.org/10.1115/GT2007-27981) | 以局部灵敏度传播参数不确定性 → 跨接触模式时抽样复核。 | [GT2007-27981](../papers/2007_stochastic_response/README.md) |
| 2008 [Petrov · 峰值灵敏度会议稿](https://doi.org/10.1115/GT2008-50481) | 同时计算峰频和峰值导数 → 同步记录两者随参数的变化。 | [GT2008-50481](../papers/2008_peak_sensitivity/README.md) |
| 2009 [Petrov · 峰值灵敏度期刊版](https://doi.org/10.1115/1.2969094) | 直接峰值轨迹与多条扫频曲线对照 → 复核同一叶尖自由度、同一峰。 | [1.2969094](../papers/2009_peak_sensitivity/README.md) |
| 2009 [Petrov · 稳健性](https://doi.org/10.1016/j.ymssp.2008.03.008) | 推广到线性部件和激励的导数 → 需要保留 $A_pq$ 和 $-F_{E,p}$。 | [j.ymssp.2008.03.008](../papers/2009_response_robustness/README.md) |
| 2011 [Petrov · 多参数寻优](https://doi.org/10.1115/DETC2011-48123) | 设计变量沿多维路径变化 → 单一预载轨迹给出局部候选，仍要比较不同支。 | [DETC2011-48123](../papers/2011_multiparametric_peaks/README.md) |
| 2017 [谭元球等 · 失谐叶盘受迫响应](https://doi.org/10.7527/S1000-6893.2017.221305) | 求频率失谐和节点质量对最大幅值的一、二阶导 → 明确物理参数到矩阵的映射。 | [S1000-6893.2017.221305](../papers/2017_mistuning_sensitivity/README.md) |
| 2019 [Koscso 等 · 各向异性模态](https://doi.org/10.1115/1.4040900) | 残余向量补偿截断模态对振型导数的贡献 → 单独核验模态导数收敛。 | [1.4040900](../papers/2019_anisotropic_modes/README.md) |
| 2019 [Koscso 与 Petrov · 各向异性受迫响应](https://doi.org/10.1115/1.4044883) | 取向经模态数据传递到摩擦响应 → 保留结构参数导数通路。 | [1.4044883](../papers/2019_anisotropic_response/README.md) |
| 2019 [Rajasekharan 与 Petrov · 静力不确定性](https://doi.org/10.1002/eng2.12043) | 对静变形比较随机森林与多项式混沌 → 属于外层统计分析，不能推断动态稳定性。 | [eng2.12043](../papers/2019_static_uncertainty/README.md) |

### 自激、分岔和失稳

| 年份与文献 | 方法或发现 → 对本库的启示 | 条目 |
| --- | --- | --- |
| 2011 [Petrov · 颤振极限环](https://doi.org/10.1115/GT2011-46188) | 自激周期解频率未知 → 用相位条件去掉时间平移自由度。年份按附件首页，库中记作 2010。 | [GT2011-46188](../papers/2011_flutter_energy/README.md) |
| 2014 [Petrov · 极限环灵敏度](https://doi.org/10.1115/GT2014-26673) | 接触与模态参数同时影响自激幅值和频率 → 求导时保留相位约束。 | [GT2014-26673](../papers/2014_flutter_sensitivity/README.md) |
| 2015 [Petrov · 分岔定位与切支](https://doi.org/10.1115/GT2015-43670) | 判别增广 Jacobian 并构造出射切向 → 文中 13.6 Hz 分支点需要直流项，只保留奇次会漏支。 | [GT2015-43670](../papers/2015_symmetry_breaking/README.md) |
| 2016/17 Petrov · [会议稿](https://doi.org/10.1115/GT2016-57959)与[稳定性期刊版](https://doi.org/10.1115/1.4034353) | 线性和二次特征问题、模态降阶 → 分开检查轨道和变分问题的阶数。同一记录下两个附件。 | [GT2016-57959](../papers/2016_periodic_stability/README.md) |
| 2017 [Petrov · 稳定性灵敏度](https://doi.org/10.1115/GT2017-64023) | 式 (21)–(22) 引入左右特征向量 → 同时检查特征根分离与分母条件。 | [GT2017-64023](../papers/2017_stability_sensitivity/README.md) |
| 2018 [Petrov · 失稳边界](https://doi.org/10.1115/GT2018-76545) | 追踪给定增长率的解，辅助寻找孤立分支 → 仅从一个初值扫频无法保证覆盖全部分支。 | [GT2018-76545](../papers/2018_instability_boundary/README.md) |

## 5　公开资料补查

以下按主题在 Crossref 和 OpenAlex 补查，限 2021 年以后的代表性工作。未逐页核对这些论文，也未把会议、预印本及期刊版本重复计入本地覆盖数。

| 文献与核对层级 | 与本项目的关系 |
| --- | --- |
| [Vadcard 等，2022](https://doi.org/10.1016/j.jsv.2022.116950) · 题录 | 振动碰撞的拉格朗日接触形式。向刚性极限扩展时，可另设反力未知量，并规定有入射速度时的冲击定律。 |
| [Wu 等，2022](https://doi.org/10.1016/j.ymssp.2022.109057) · 题录 | Floquet–Hill 稳定性算法。适合作为谱筛选与时域对照的后续阅读。 |
| [Zhou 等，2023](https://doi.org/10.1016/j.cnsns.2023.107189) · 题录 | 事件驱动的 Gauss 积分与稳定性。对分段内无法解析积分的新力律，可测试逐区间高斯求积。 |
| [Jing、Zang 与 Petrov，2023](https://doi.org/10.1115/1.4063586) · 摘要 | 变转速瞬态响应对失谐和加减速率的灵敏度。恒频稳态扫频不能直接代表穿越共振的瞬态。 |
| [Sun 等，2024](https://doi.org/10.1016/j.cja.2023.11.026) · 摘要 | 全三维干摩擦运动轨迹和解析 Jacobian。扩展双切向时要保留滑移方向之间的耦合。 |
| [Jing、Zang 与 Petrov，2024](https://doi.org/10.1115/1.4066290) · 摘要 | 对变转速下累计疲劳损伤做梯度优化。损伤目标还需要应力恢复和载荷历程。 |
| [Zara 等，2025](https://doi.org/10.1115/1.4067218) · 摘要 | 在所研究的阻尼器模型中，静动态分开求解高估了响应不确定性。摩擦多解对照需记录静切向力和直流平衡。 |
| [Petrov，2026](https://doi.org/10.1002/jegt.70093) · 摘要 | 用调谐叶盘的模态与动态柔度数据构造失谐降阶模型。建议模型接口同时保留模态基、接触映射和参考柔度。 |
