# 单晶取向与模态导数

[High-Fidelity Sensitivity Analysis of Modal Properties of Mistuned Bladed Disks Regarding Material Anisotropy](https://doi.org/10.1115/1.4040900)

## 算例和图号

- 图1–8　取向定义、单叶片固有频率和振型变化
- 图9–19　叶盘高阶模态、导数误差及取向敏感性

## 复算所需输入

缺少晶体弹性张量、取向旋转约定、网格和材料导数矩阵。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
\lambda_p=\phi^T(K_p-\lambda M_p)\phi,\qquad\phi^TM\phi=1
$$

公式适用于简单特征值。近重根需改比子空间，检查残余向量补偿和模态截断。
