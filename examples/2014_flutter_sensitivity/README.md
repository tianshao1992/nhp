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
