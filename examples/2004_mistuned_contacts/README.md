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
