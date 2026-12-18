# ContaDyn 台架验证

[Validation of New Numerical Analysis Tools for Nonlinear Forced Response in Anisotropy-Mistuned Bladed Disks With Friction Joints](https://doi.org/10.1115/GT2022-82040)

## 算例和图号

- 图2–14　阻尼器、谐波收敛、接触参数与调谐响应
- 图15–21　失谐包络、逐叶幅值分布和叶冠接触状态

## 复算所需输入

缺少试验转速、叶片编号和幅值、激振标定、调谐及失谐矩阵、接触几何。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
\bar A=n^{-1}\sum_j A_j,\quad \sigma_A^2=n^{-1}\sum_j(A_j-\bar A)^2
$$

按叶片身份匹配峰值，分别报告整盘均值与离散度。上式为总体描述统计，试验重复性应另列。

## 八叶盘叶冠扩展 · 增大激励，寻找首次分离与直流偏移

图 17–18 将局部分离和直流偏移联系起来。这里追踪面积平均接头的相对法向压缩均值、最大间隙和开离时长，不等同于试验单点位移。

2800 Hz、0.105 N 时，轴向激励约 1.04024 N 后开始分离。3 N 时分离占 41.56%，最大间隙 1.329 µm，相对压缩均值仅 −1.115 nm。均值很小仍可能有大间隙，不能以均值代替瞬时开闭判据。

> 本篇叶冠对照的图号和趋势依据原文全文缓存、图注及正文。未取得该版 PDF 图像，页码据连续页脚推定，未从曲线取点。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2022_contadyn_validation.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
