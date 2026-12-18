# Petrov 方法研究

这里按**要验证的问题**组织实验。每个目录包含模型假设、公式、运行入口、数值对照和结论适用范围。[逐篇复算](../examples/README.md)保留论文原有的条件与读图依据。[数值核心](../docs/architecture.md)只接收通用模型和算法，研究脚本可以组合多篇工作。

## 从一个问题开始

**有限元计算**　[现有模块、CUDA 加速与 Craig–Bampton](cuda_fem/README.md) 给出 60,912 自由度的 CPU/GPU 对照。[相邻叶冠模型](shroud/README.md) 包含 8 叶盘的两种单元、存档频率对比和 144 扇区模型的几何审核。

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
2. **将峰值与失稳边界放到同一参数平面。** 用 [2006 年驻值方程](../examples/2006_direct_resonance/README.md)和 [2018 年目标增长率](../examples/2018_instability_boundary/README.md)分别延拓。只有 Fourier 状态、参数和接触序列都匹配，才能把交点判为该峰的稳定性变化。通过临界点两侧重求解核实。
3. **让两处接头分别发生粘滑与分离。** 从全粘基准过渡到两个有独立历史的接触元件，先验证连接节点作用反作用和虚功，再检查各谐波柔度、峰值和增长率随模态数的收敛。真实叶盘验证另需[工程矩阵与界面映射](../docs/fem_plan.md)。

以上三项是待验证的问题。单个算例的收敛、局部导数吻合和定频根计数各自提供不同的证据。
