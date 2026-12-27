# 单晶取向与模态导数

[High-Fidelity Sensitivity Analysis of Modal Properties of Mistuned Bladed Disks Regarding Material Anisotropy](https://doi.org/10.1115/1.4040900)

## 算例和图号

- 图1–8　取向定义、单叶片固有频率和振型变化
- 图9–19　叶盘高阶模态、导数误差及取向敏感性

## 复算所需输入

缺少晶体弹性张量、取向旋转约定、网格和材料导数矩阵。本篇的八叶盘扩展采用独立设定，原模型仍待补齐。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
\lambda_p=\phi^T(K_p-\lambda M_p)\phi,\qquad\phi^TM\phi=1
$$

公式适用于简单特征值。近重根需改比子空间，检查残余向量补偿和模态截断。

## 八叶盘叶冠扩展 · 晶向改变后，怎样验证频率和振型的导数

参照图 3–6 的取向扫描和导数检验。八个扇区各自采用同一局部晶向，叶冠自由，选节径 4 的前两个简单模态。这里检验各向异性的计算方法，未引入逐叶失谐。

局部晶轴绕 x 轴转过 0° 至 45°，第一阶频率由 2388.21 升至 2888.37 Hz。12° 时解析斜率为 9.8661 Hz/度。中心差分步长从 2° 减至 0.01°，频率导数相对误差由 7.38×10⁻⁴ 降至 2.52×10⁻⁸，振型导数的质量范数相对误差由 2.73×10⁻³ 降至 5.28×10⁻⁸。

[材料装配](../material.py)将整个扇区设为立方晶体。示范常数 $(C_{11},C_{12},C_{44})=(246,147,125)$ GPa，密度沿用 7860 kg/m³。设 $\mathbf n_i$ 为三条旋转后的晶轴，$\epsilon$ 为应变，$\eta$ 为虚应变。装配下列双线性型。

$$
C_{12}\operatorname{tr}\epsilon\operatorname{tr}\eta+
2C_{44}\epsilon:\eta+
(C_{11}-C_{12}-2C_{44})\sum_{i=1}^3(\mathbf n_i^T\epsilon\mathbf n_i)(\mathbf n_i^T\eta\mathbf n_i).
$$

绕单个晶轴旋转具有 90° 周期，四阶张量只留下常数与四倍角项。取 0°、45°、22.5° 三次装配得到 $K=A+B\cos4\theta+C\sin4\theta$。对弧度求导，$K'=4(C\cos4\theta-B\sin4\theta)$。质量矩阵与角度无关。由上式的 $\lambda'$ 得出 $f'=\lambda'/(4\pi\sqrt\lambda)$，再解带归一化约束的方程。

$$
(K-\lambda M)\phi'=(\lambda'M-K')\phi,\qquad \phi^TM\phi'=0.
$$

差分前按质量内积匹配并统一振型符号，否则任一次向量翻号都会破坏差分。相邻 1° 样本最低质量 MAC 为 0.9989，最大相对特征残差为 $3.20\times10^{-11}$ 量级。程序拒绝近重根或配对不清的情形。`orientation.csv` 保存频率和逐度斜率，`derivatives.csv` 的斜率单位为 Hz/rad。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

按[文献索引](../README.md)准备网格后，在仓库根目录运行 `python -m papers.2019_anisotropic_modes.fem`。本机图表位于 `results/fem/`，测试见 [test_petrov_material.py](../../tests/test_petrov_material.py)。
