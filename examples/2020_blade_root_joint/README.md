# 叶根接头建模

[Blade Root Joint Modelling and Analysis of Effects of Their Geometry Variability on the Nonlinear Forced Response of Tuned and Mistuned Bladed Disks](https://doi.org/10.1115/GT2020-15225)

## 算例和图号

- 图1–10　接触压力、模态截断、谐波截断及多点约束
- 图11–24　接触离散、刚度、调谐与各向异性失谐响应

## 复算所需输入

缺少面片面积、预压分布、节点对应、约束、模态和失谐数据。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
k_i=\kappa_i A_i,\qquad K_c=S^T\operatorname{diag}(k_i)S
$$

文中 $10^4$–$10^8$ MPa/mm 是面刚度。先乘节点分摊面积得到 N/mm，再分开检查网格、模态和谐波收敛。
