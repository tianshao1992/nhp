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
