# 气动耦合失谐响应

[A Method for Forced Response Analysis of Mistuned Bladed Discs With Aerodynamic Effects Included](https://doi.org/10.1115/GT2009-59634)

## 算例和图号

- 图1–4　前后行波、气动频移与阻尼
- 图5–11　正负阶次激励、逐叶幅值、模态参与及能量分配

## 复算所需输入

缺少频变气动阻抗、复模态、失谐向量和行波载荷。本文保留原文的对照对象及核验步骤，未生成替代数据。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
A_h=K-(h\omega)^2M+i h\omega C+Z_a(h\omega)
$$

固定行波正号约定，先核对气动阻尼。峰值导数应含气动阻抗随频率的导数。
