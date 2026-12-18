# 极限环灵敏度

[Sensitivity Analysis of Multiharmonic Self-Excited Limit-Cycle Vibrations in Gas-Turbine Engine Structures With Nonlinear Contact Interfaces](https://doi.org/10.1115/GT2014-26673)

## 算例和图号

- 图1–12　悬臂的颤振强度、摩擦参数、极限环及其导数
- 图13–28　组合参数路径上的幅值、频率和灵敏度

## 复算所需输入

缺少气动负阻尼、模态归一化、接触参数和原始结构矩阵。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
G=(R,\psi),\quad G_{(q,\omega)}(q_p,\omega_p)^T=-G_p
$$

自激问题需要独立相位约束 $\psi=0$ 消除时间平移。沿同一极限环支作扰动复解，不能套用外激驻值条件。

## 八叶盘叶冠扩展 · 取消外力，检查摩擦能否限制自激振幅

图 1–12 讨论颤振强度及摩擦参数对极限环的影响。本例只保留 EO4 第一轴向模态、恒法载宏滑和给定的净负阻尼。通过能量平衡和粘滑分段打靶交叉验证。

0.5 N 预压、净负阻尼比 1% 时，时域打靶给出接头基幅 1.780 和 10.172 µm，峰值截面返回乘子约为 0.745 和 1.053。小环稳定，大环不稳定。此处的振幅是接头相对量，假设负阻尼无法预测实际涡轮的颤振速度。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2014_flutter_sensitivity.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
