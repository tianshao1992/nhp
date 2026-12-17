# 各向异性受迫响应

[Sensitivity and Forced Response Analysis of Anisotropy-Mistuned Bladed Disks With Nonlinear Contact Interfaces](https://doi.org/10.1115/1.4044883)

## 算例和图号

- 图1–9　双叶片 FE、谐波收敛、取向失谐和导数验证
- 图10–20　整盘逐叶响应、最大值、失谐模式与灵敏度

## 复算所需输入

缺少晶体取向样本、叶片模型、接触节点、激振和模态数据。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
J q_\alpha=f_{l,\alpha}-A_\alpha q-F_{n,\alpha}
$$

取向扰动先传到模态和接触投影，再求响应。保持同一叶片和频率检验局部梯度，之后比较包络。
