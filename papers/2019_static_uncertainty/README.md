# 静力响应不确定性

[Uncertainty and global sensitivity analysis of bladed disk statics with material anisotropy and root geometry variations](https://doi.org/10.1002/eng2.12043)

## 算例和图号

- 图1–7　五种松树形叶根几何、网格、位移及代理模型误差
- 图8–11　9 与 30 叶片模型的轴向和径向位移及 Sobol 指数

## 复算所需输入

缺少叶根几何、样本和压力边界、静力位移、训练验证划分。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
S_i=\mathrm{Var}(\mathrm{E}[Y\mid X_i])/\mathrm{Var}(Y)
$$

静力问题需单独求解平衡。分离训练与验证样本，核查位移量纲与方差收敛，不能用动态峰值代替。
