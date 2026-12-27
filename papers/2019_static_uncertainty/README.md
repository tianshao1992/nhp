# 静力响应不确定性

[Uncertainty and global sensitivity analysis of bladed disk statics with material anisotropy and root geometry variations](https://doi.org/10.1002/eng2.12043)

## 算例和图号

- 图1–7　五种松树形叶根几何、网格、位移及代理模型误差
- 图8–11　9 与 30 叶片模型的轴向和径向位移及 Sobol 指数

## 复算所需输入

缺少叶根几何、样本和压力边界、静力位移、训练验证划分。本篇的八叶盘扩展采用独立设定，原模型仍待补齐。

## 拿到数据后的检查

用本库记号表示可独立核查的关系。

$$
S_i=\mathrm{Var}(\mathrm{E}[Y\mid X_i])/\mathrm{Var}(Y)
$$

静力问题需单独求解平衡。分离训练与验证样本，核查位移量纲与方差收敛，不能用动态峰值代替。

## 八叶盘叶冠扩展 · 晶向和叶颈尺寸怎样影响静挠度

参照图 5、10、11 的静力位移与 Sobol 指数。独立改变扇区晶向和叶颈宽度，在离心载荷和轴向外力下求解单边叶冠接触。图号和页码按 Zotero 全文索引定位，未逐页核对原始 PDF。

13×13 点加权求积中，晶向对轴向和径向位移的一阶 Sobol 指数为 0.99843、0.98746。9×9 增至 13×13 时径向均值仅改变 0.000048 µm，开离权重却从 69.79% 变成 67.82%。接触开闭是跳变量，位移统计量的收敛不能代替开离概率的收敛。

采用[旋转立方晶体](../2019_anisotropic_modes/README.md)的示范常数，$\theta$ 在 2° 至 22° 独立均匀取值。叶颈宽度扰动 $\xi$ 在 ±8% 均匀取值。局部坐标以 mm 计，按 $x'=x(1+\xi[1-|y-29|/4]_+)$ 改动叶颈网格，保持盘切面和叶冠不动。扇区间不设失谐，每个几何样本重新检查高斯点雅可比并装配质量和刚度。用 1000 rad/s 的参考构形离心体力和每扇区 1 N 轴向力加载，忽略大变形、应力刚化和切向摩擦。

取面积平均压紧方向 $b$、装配过盈 $\delta=4$ µm 和 $k_n=10^7$ N/m。一次稀疏分解求出自由响应 $u_0=K^{-1}f$ 和单位反力影响 $w=K^{-1}b^T$，再回代闭合力。

$$
N=\frac{k_n[\delta+b u_0]_+}{1+k_n b w},\qquad
u=u_0-w N,\qquad Ku+b^TN=f.
$$

`statics.csv` 给出 3、5、9、13 阶 Gauss–Legendre 张量求积的均值、标准差、开离权重与方差分解。`samples.csv` 逐点保留位移、反力、权重和力残差。13 阶中 106 个开离点占 169 个样本，概率按权重相加。两侧叶冠表面的面积平均位移用于比较。模型没有原文枞树形叶根与压力边界，不能外推原文叶根应力或不同叶片之间的统计分布。

[模型与单位](../../docs/disk_contact.md) · [本篇有限元脚本](fem.py) · [逐图对照表](comparison.csv)

按[文献索引](../README.md)准备网格后，在仓库根目录运行 `python -m papers.2019_static_uncertainty.fem`。本机图表位于 `results/fem/`，测试见 [test_petrov_material.py](../../tests/test_petrov_material.py)。
