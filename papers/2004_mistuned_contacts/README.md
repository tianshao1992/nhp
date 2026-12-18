# 失谐与接触离散性

[Method for Analysis of Nonlinear Multiharmonic Vibrations of Mistuned Bladed Discs With Scatter of Contact Interface Characteristics](https://doi.org/10.1115/GT2004-53891)

## 算例和图号

- 图1–4　8 扇区、5760 自由度模型，损耗因子 0.003，间隙名义值 0.5 mm、离散值 0.3–0.8 mm
- 图5–10　比较接触与叶片失谐、响应包络和最大放大系数

## 复算所需输入

缺少扇区矩阵、接触映射、逐片间隙序列与失谐样本。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
Y_h=S(K+i h\omega C-(h\omega)^2M)^{-1}S^T
$$

先检验线性极限与静态柔度，再比较叶片峰频和放大系数。上式采用黏性阻尼记号，复刚度损耗因子需按原式单独处理。

## 八叶盘叶冠扩展 · 给八个接头不同的预压

图 1–10 分析接触参数离散和结构失谐。保留叶片质量和刚度一致，仅给八个接头施加零均值、最大 ±10% 的预压偏差。

整盘按空间傅里叶分解后再耦合接头。2700 Hz 最大调谐比为 1.0224，在第 5 片，2800 Hz 为 1.0079，移到第 1 片。这里的比值只针对指定频率，不能当作全频带放大率。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2004_mistuned_contacts.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
