# 探索中的算例 / Research

[三条稀疏求解路线和双机测试](benchmarks/gpu_validation/README.md) · [工业算例](benchmarks/industrial/README.md) · [算法与命令](sparse_solvers/README.md)

这里放暂时性的想法和试验。一个问题一个目录，先写清假设、最小运行命令和能推翻该假设的检查。保留未解决的问题和失败工况。已有实验与计时记录继续作为探索依据。

## 成熟后放在哪里

| 可以复用的内容 | 归档位置 |
| --- | --- |
| 有明确载荷、参数和核验结果的完整算例 | [demo](../demo/README.md)，教学模型接续两位编号 |
| 解释误差、收敛性或某一步求解技巧的对照实验 | [docs/methods](../docs/methods/README.md)，写成从头可运行的 Notebook |
| 按论文图号核验原模型或提供替代算例 | [papers](../papers/README.md)，分开说明输入和可比范围 |
| 已被不同问题验证的通用方法 | [nhp](../nhp/)，附独立回归测试 |

迁出后只保留必要的探索记录，用链接指向正式实现，避免两份求解逻辑同时演变。

[逐篇复算](../papers/README.md)保留论文原有的条件与读图依据。[数值核心](../docs/architecture.md)只接收通用模型和算法，研究脚本可以组合多篇工作。

## 从一个问题开始

[失谐与转速研究总览](mistuning/README.md)收录可复算的台架测量和有限元基准。[22 叶风扇](../docs/blade_mistuning.md)用完整结构的平衡方程检查快速扫频的误差。

**失谐叶盘**　[13 叶涡轮实测与原始锤击重放](mistuning/wheel.md)逐片比较两种测量方法。[径流涡轮的 100 次冲击](mistuning/radial.md)用一半试验预测另一半的复速度谱。[八叶盘预压离散](../docs/mistuning_transfer.md)核对反向行波复用与非线性接头的灵敏度。

**转速与离心刚化**　[20 叶整体叶盘](mistuning/blisk20.md)在静止和 10,000 rpm 比较周期扇区与 code_aster 整盘计算。[80 叶末级汽轮机](mistuning/steam.md)核查两个降速试验的叶尖定时读数与应变测量，保留图表之间的矛盾。

**工业基准**　[下载与测试方案](benchmarks/industrial/README.md)提供 15 个公开结构与传热系统的下载、离线校验、静态分组、复频响与时程核对方法。

**稀疏求解器怎样选**　[PCG 与稀疏直接法](sparse_solvers/README.md)从可控谱算例到叶冠与整盘，检查预条件、真实残差、弱模态响应、罚刚度、线程与批量回代。包含可选 PARDISO、cuDSS 和 CUDA Graph 路径。

**有限元计算**　[现有模块、CUDA 加速与 Craig–Bampton](cuda_fem/README.md) 给出 60,912 自由度的 CPU/GPU 对照。[相邻叶冠模型](sector_mesh/README.md) 包含 8 叶盘的两种单元、存档频率对比和 144 扇区模型的几何审核。

| 问题 | 方法来源 | 本项目的检验 |
| --- | --- | --- |
| [事件积分已经准确，为什么大刚度仍不收敛？](stiff_contact/README.md) | Petrov & Ewins 2003，式 (35) | 固定 $H=10$ 和投影，对比线性初值与增刚路径，再用区间 Gauss 求积复查 |
| [不看扫频曲线，能独立找回摩擦分离的三解吗？](contact_branches/README.md) | 2003 接触模型与 2017 稳定性灵敏度 | 以接触持续角求初值，核对三次主支穿越、滑块记忆与同支导数 |
| [降阶后匹配参考柔度，峰频就准了吗？](interface_reduction/README.md) | 2004 界面凝聚、2006 驻值条件及 2010 参考柔度 | 双接头共用节点，在同一参考频率比较柔度修正与附加斜率修正 |

**公开有限元模型**　[哪套叶根或叶尖模型适合验证 Petrov 方法？](blade_contact/README.md) 对照 TurboTopo 的 40 个频响点，检查双燕尾试件与叶尖碰摩模型的线性极限。该研究需额外下载数据，运行方式见专题末尾。

**三维接触与整盘**　[三维叶根摩擦接触的收敛性](blade_contact/study.md) 检查谐波阶数、切向滑移和轴向静力平衡。[整盘研究](full_annulus/README.md) 提供 Academic Rotor、FW05 和 TD-45 的实际网格核验与计算边界。

在仓库根目录运行。安装依赖后每条命令都可独立执行，不需要上次计算的结果。

```bash
python -m pip install -e ".[demo]"
python -m research.stiff_contact.run
python -m research.contact_branches.run
python -m research.interface_reduction.run
python -m unittest discover -s tests -p "test_research_*.py"
```

数值表和图写到各主题的 `results/`，该目录由 Git 忽略。各篇内嵌的是本轮实算的文档插图。接触实验使用 rad/s，降阶实验使用 Hz。

## 后续研究与验收

1. **把单次分离搜索扩展到两次分离。** 从[两个已知双分离窗口](../docs/contact_wide.md)进入，解四个有序事件的周期闭合条件。用直接时域积分核对过零次数和相位，再与 HB 截面逐根配对。擦边点需单独求相切条件。
2. **将峰值与失稳边界放到同一参数平面。** 用 [2006 年驻值方程](../papers/2006_direct_resonance/README.md)和 [2018 年目标增长率](../papers/2018_instability_boundary/README.md)分别延拓。只有 Fourier 状态、参数和接触序列都匹配，才能把交点判为该峰的稳定性变化。通过临界点两侧重求解核实。
3. **让两处接头分别发生粘滑与分离。** 从全粘基准过渡到两个有独立历史的接触元件，先验证连接节点作用反作用和虚功，再检查各谐波柔度、峰值和增长率随模态数的收敛。真实叶盘验证另需[工程矩阵与界面映射](../docs/fem_plan.md)。

以上三项是待验证的问题。单个算例的收敛、局部导数吻合和定频根计数各自提供不同的证据。
