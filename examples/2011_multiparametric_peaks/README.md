# 多参数峰值寻优

[Multiparametric Analysis of Resonance Peak Vibrations for Nonlinear Jointed Structures](https://doi.org/10.1115/DETC2011-48123)

## 算例和图号

- 图1–5　参数路径和带叶冠盘的响应与峰值
- 图6–10　叶根过盈，图11–16　阻尼器激振和摩擦参数

## 复算所需输入

缺少三种 FE 模型、接触位置与载荷、参数范围和约束。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
G=(R,\partial_\omega \|Pq\|^2),\qquad G_z z_s=-G_p p_s
$$

沿路径联立求解 $z=(q,\omega)$。用多起点及边界曲线检验候选最优值，不能据单支宣布全局最优。
