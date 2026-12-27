# 各向异性受迫响应

[Sensitivity and Forced Response Analysis of Anisotropy-Mistuned Bladed Disks With Nonlinear Contact Interfaces](https://doi.org/10.1115/1.4044883)

## 算例和图号

- 图1–9　双叶片 FE、谐波收敛、取向失谐和导数验证
- 图10–20　整盘测点、逐叶响应、最大值、失谐模式与灵敏度。图 10 标出测点，图 17 给出失谐响应包络。

## 复算所需输入

缺少晶体取向样本、叶片模型、接触节点、激振和模态数据。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
J q_\alpha=f_{l,\alpha}-A_\alpha q-F_{n,\alpha}
$$

取向扰动先传到模态和接触投影，再求响应。保持同一叶片和频率检验局部梯度，之后比较包络。

## 八叶盘叶冠扩展 · 整体响应接近时，局部接触会不会不同

[网格扩展](../../docs/shroud_patches.md)用最多 256 个节点对核查局部开离和微滑。[实验 18](../../docs/methods/18_shroud_stick.ipynb)演示如何发现采样漏判。

参照图 6(a)、6(b) 的接触面离散问题，对比面积平均接头和 16 个节点对。两者均使用双切向摩擦圆和全阶稀疏柔度。材料保持各向同性，未引入晶体取向失谐。

2800 Hz、0.105 N 时轴向基幅仅差 0.000023 µm，但单点预测全程接触，16 点有 4 点开离，最长占周期 11.70%。4.6 N 时单点全粘，16 点仍有 4 点滑移，耗能 0.965 µJ。曾滑移节点的面积占比与滑移时间不同。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

在仓库根目录运行 `python -m papers.2019_anisotropic_response.fem`，首次使用请先按[文献索引](../README.md)准备网格。结果在本篇 `results/fem/`。
