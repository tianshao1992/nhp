# 摩擦参数实测与估计

[Measured and estimated friction interface parameters in a nonlinear dynamic analysis](https://doi.org/10.1016/j.ymssp.2011.10.005)

## 算例和图号

- 图2–8　台架、滞回环、材料、摩擦系数和切向刚度
- 图9–13　试验台 FE、实测与仿真频响、接触离散和均值参数

## 复算所需输入

缺少法载及力位移同步时序、温度、表面状态、装置校准与试验台矩阵。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
\mu=|T_\mathrm{slip}|/N,\qquad k_t=\Delta T/\Delta x_\mathrm{stick}
$$

从滑移平台与粘着段斜率分别识别参数，保留跨周期离散性。逐次检查峰频、峰高和环面积。
