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

## 八叶盘叶冠扩展 · 穷举四高四低的叶冠预压排列

图 1–9 从多种失谐分布中寻找逐叶最大响应。本例只扰动八个接头的预压，四个 0.55 N（H）和四个 0.45 N（L），叶片结构保持一致。

70 种排列按旋转分为 10 类。2700 Hz 时最坏代表 HHLLHHLL 使第 4、8 片并列放大 6.04%，2800 Hz 时 HHLHLLHL 的第 2 片放大 2.19%。H5 复核两类排序第一。最坏仅指这组离散排列和调谐初值求得的定频解。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2001_worst_mistuning.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
