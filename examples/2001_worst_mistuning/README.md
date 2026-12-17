# 最坏失谐

[Analysis of the Worst Mistuning Patterns in Bladed Disc Assemblies](https://doi.org/10.1115/2001-GT-0292)

## 算例和图号

- 图1–6　26 叶片风扇盘，比较详细模型、简化模型、初始及优化后失谐分布
- 图7–9　高压涡轮盘，比较优化历程与逐叶最大振幅

## 复算所需输入

缺少逐叶模态与约束、制造偏差边界、频带和激励阶次。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
J(\delta)=\max_{j,\omega\in\Omega}\lvert P_jq(\omega,\delta)\rvert
$$

保留控制峰的叶片编号。若最大值在不同叶片间切换，先检验单侧方向导数，再判断优化是否收敛。
