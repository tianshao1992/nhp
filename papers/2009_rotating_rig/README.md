# 旋转台架与气动试验

[Forced Response of Mistuned Bladed Discs in Gas Flow: A Comparative Study of Predictions and Full-Scale Experimental Results](https://doi.org/10.1115/GT2009-59632)

## 算例和图号

- 图1–9　装置、Campbell 图、重复测量与 CFD 尾迹
- 图10–25　模态、气动激振、调谐与失谐转子逐叶响应

## 复算所需输入

缺少转速同步时序、应变计映射、数值流场、结构模型和校准值。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
f_\mathrm{exc}=\lvert EO\rvert\,n_\mathrm{rpm}/60
$$

先按阶次将转速换为 Hz，再由应变恢复算子比较相同测点。位移峰值不能直接替代应变。
