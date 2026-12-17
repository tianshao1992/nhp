# 叶根微滑模态阻尼

[Analysis of Nonlinear Modal Damping due to Friction at Blade Roots Using High-Fidelity Modelling](https://doi.org/10.1115/GT2018-76546)

## 算例和图号

- 图1–8　接触模型、模态、迟滞环和叶尖幅值
- 图9–21　不同模态、节径、振幅、接触刚度和阻尼

## 复算所需输入

缺少叶根压力、接触面积、微滑材性、振型及能量归一化。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
\zeta_\mathrm{eq}\simeq\frac{\sum_j\oint T_j\,dx_j}{4\pi E_\mathrm{max}}
$$

先把叶尖振幅映射到每个接触位置，再累计耗能。该式是轻阻尼能量核验，单个宏观滑块无法代表分布式微滑。
