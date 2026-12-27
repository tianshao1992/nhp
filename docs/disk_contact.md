# 八叶盘叶冠摩擦与分离

[逐步运行 Notebook](../demo/05_disk_contact.ipynb) · [返回文献索引](../papers/README.md) · [NDCSI4-2018 原模型](https://doi.org/10.1007/978-3-030-12391-8_27)

**叶冠压得越紧，减振就越好吗？** 首个轴向峰在接头能够部分滑移时最低。继续提高预压，滑移时间缩短，接头逐渐全粘，峰值重新升高。在法向响应主导的另一个频带，同一频率还能出现三组开闭状态不同的周期解。以下结论来自同一八叶盘的数值实验，与 Petrov 各篇工作定性对照。

## 复算和阅读

在仓库根目录运行以下命令。默认使用 CPU、双精度和单线程 BLAS。

```bash
python -m pip install -e ".[fem,demo,notebooks]"
python -m papers.fem --download
```

生成的 `papers/results/index.html` 内嵌全部曲线，可离线打开和放大。如已按[文献索引](../papers/README.md)准备原文页，可按图号切换左右对照。数据在各篇 `papers/<paper>/results/fem/`，文件名与原论文复算分开。第三方网格、图表、CSV 和已执行的 Notebook 输出均不纳入此次提交。

- `python -m papers.fem` 复用已缓存的 H8 网格，按专题顺序重新求解。
- `python -m papers.fem --paper 2006_direct_resonance` 只算扫频和共振轨迹。`--help` 列出可选论文。每篇只写自己的目录，单篇图页可从 `papers/2006_direct_resonance/results/fem/index.html` 打开。
- `python -m papers.fem --report` 读取已有各篇结果刷新图册，无需网格、Pandoc 或联网。缺图或缺表会明确报错。
- `python -m unittest discover -s tests -p "test_shroud*.py"` 运行回归检查。未缓存网格的机器会跳过需要它的测试。

### 网格加密和全阶非线性核验

[叶冠局部分离和微滑](shroud_patches.md)采用一个法向与两个切向，分开检验结构网格、接触面分区和切向时间步长。与下文单切向平均接头的峰值对照时，请留意预载和接触模型的区别。

[五档网格的结果与公式](disk_refinement.md)列出了频率、幅值和多解区间。已有网格时可在根目录运行以下两项独立检查。默认只做前两档，输出留在对应论文的 `results/fem/mesh_*`。使用 `--solver pardiso` 时须将 `MKL_RT` 设为 oneMKL 运行库的绝对路径。

```bash
python -m papers.2010_reduced_frf.refinement --max-split 2
python -m papers.2018_instability_boundary.mesh_folds --split 1 2
```

第一项将同一扇区每条单元边等分，对照模态解和全阶稀疏解的 H3 受迫峰，另算全阶峰处的耗能和预压导数。第二项用 H7 延拓两条折叠线，在二者之间以全阶柔度重算三个周期解。两项均保持接头参数和面积合力，独立检查有限元平衡、相对位移和周期功。全阶指每个谐波保留该扇区的全部自由度，仍有谐波截断和面积平均假设。折叠线不能替代全盘稳定性计算。

### 同一模型的 CPU 和 GPU 对照

[有限元与摩擦计时](../research/benchmarks/README.md)比较 scikit-fem、Warp CPU 和 Warp CUDA。可在下方 `problem(...)` 中加入 `backend="warp", device="cpu"` 或 `backend="warp", device="cuda:0"`。这两个参数只影响 H8 装配，`derivatives` 独立选择接触导数。运行 `python -m research.sector_mesh.benchmark --warp` 可比较三个预压、两种谐波阶数下的时间、Fourier 系数、接触状态及能量收支。

### 模型及量纲

使用 [NDCSI4-2018 的 case 1](https://github.com/jenovencio/NDCSI4-2018/tree/cfa8da853e86cf47ac55d5d4d34b5b9080eb1c02/cases/case_1)。[输入模块](../nhp/models/ndcsi4.py) 校验固定版本的 SHA-256，仅解析数值块。内孔固支，盘体周期切面连续，相邻叶冠允许分离、粘着和滑动。每扇区 572 节点、303 个八节点六面体。默认由 [scikit-fem 组装](../nhp/fem/assembly.py) 一致质量和线弹性刚度，$E=210$ GPa，$\nu=0.3$，$\rho=7860$ kg/m³。相邻扇区旋转 45° 后逐点配对，叶冠面约 25 mm²，9 个四边形向 16 个节点分摊面积。

| 量 | 主模型设置 | 含义 |
|---|---|---|
| 激励 | EO4，每叶 $F_z=1$ N、$F_x=0.4$ N | 扇区局部坐标，两侧各承担一半，相邻叶片反相 |
| 阻尼 | $C=\alpha M+\beta K$ | 开口 EO4 前两阶 2696.624、2989.716 Hz 均取 $\zeta=0.003$ |
| 接头 | $k_t=0.10,\ k_n=0.22$ N/µm，$\mu=0.30$ | 整接头等效量。默认一切向，分布对照使用两个切向 |
| $p$ | N | 正值为预压合力，负值表示初始间隙 $-p/k_n$ |
| 主模型截断 | 每个空间波数 24 模态，DC 至 H3 | H3 保留 1、2、3 次，各验证图另列阶数 |

接头参数、激励和阻尼为研究设定。静止盘不含转速引起的离心预应力、陀螺项或实测气动阻抗。预压力作为已平衡的输入，未从装配干涉和静力场反求。几何上的刚接极限把三向位移全部约束，摩擦全粘仍保留有限刚度，两者频率不同。

## 从有限元到谐波平衡

在 [disk.py](../papers/disk.py) 里，每一阶 $h$ 使用空间波数 $n=(h\,\mathrm{EO})\bmod 8$，包括均值项。令 $B_h$ 提取相邻叶冠面的面积平均相对位移，$*$ 表示共轭转置。接头位移用 µm，有限元位移用 m。

$$
Z_h=K_n+i h\omega C_n-(h\omega)^2 M_n,\quad
G_h=10^6 B_h Z_h^{-1} B_h^*,\quad g_h=10^6 B_h Z_h^{-1} f_h.
$$

按模态求和计算 $G_h,g_h$，补上零频全阶柔度与截断柔度之差。仅在接头坐标求解

$$
R_h=G_h^{-1}(d_h-g_h)+\widehat F_h(d,p)=0.
$$

这里 $d_t$ 为轴向相对运动，$d_n$ 压缩为正。设 $[a]_+=\max(0,a)$。沿接触轨迹有

$$
N=[p+k_n d_n]_+,\quad
F=(T,N-[p]_+),\quad
T^+=\mathrm{clip}(T^-+k_t\Delta d_t,-\mu N,\mu N).
$$

分离时 $T=0$。主模型用 [解析事件投影](../nhp/forces/analytic/friction.py) 定位开闭、粘滑与反向事件后分段积分。每周期 128 个相位点用于重构时程。事件积分根据谐波导数的根划分单调区间，再用 Brent 法定位穿越。2003 案例的 2048 点回线只用于独立检查。双切向对照用 [分布接头模型](../papers/2019_anisotropic_response/fem.py) 处理法向开闭和切向返回，并检查时间细化。每接头每周期的耗能满足

$$
W_f=\oint T\,\mathrm d d_t=\pi\sum_{h=1}^H h(T_{c,h}d_{t,s,h}-T_{s,h}d_{t,c,h}).
$$

1 N·µm = 1 µJ。法向弹性接触理论上净功为零。EO4 调谐盘的轴向基频在相邻扇区反相，因此 $A=|d_{t,1}|/2$ 是单叶两面平均轴向基幅。此换算不适用于均值、偶次分量或一般失谐盘。[逐叶求解](../papers/mistuning.py) 对每片分别恢复两侧位移。

### 峰值、导数和稳定性

[response.py](../papers/response.py) 以弧长顺序保留折返。令 $J=R_q$，正则点的切线为 $Jq_\xi=-R_\xi$。受迫峰满足 $R=0$ 与 $g=\partial_\omega(A^2/2)=0$。检查负曲率，并在峰频两侧各偏移 0.02 Hz 重求平衡。再对增广残差求导，

$$
\begin{bmatrix}R_q&R_\omega\\g_q&g_\omega\end{bmatrix}
\begin{bmatrix}q_p\\\omega_p\end{bmatrix}=
-\begin{bmatrix}R_p\\g_p\end{bmatrix}.
$$

`disk.py` 对凝聚刚度和等效载荷均保留频率的一、二阶导数。这里追踪光滑局部峰。折叠时 $J$ 奇异，不能直接沿用定频导数。

```python
from papers.disk import problem
from papers.response import amplitude, contact, peak, peak_derivative, solve

hb = problem(2.276475, mu=0.30, h=3, count=24, derivatives="analytic")
f, q = peak(hb, 2780, solve(hb, 2780))
print(f, amplitude(q) / 2, contact(hb, q))
print(peak_derivative(hb, f, q, "n0"))
```

改用 `derivatives="ad"` 可以交叉检查接触雅可比。`solve`、`peak` 使用 Hz，进入 nhp 方程时转换为 rad/s。`contact` 返回开离、滑移、粘着的周期占比及摩擦功。

[稳定性](../papers/orbits.py) 另取开口 EO4 前两个模态，保留两个相反接头的独立摩擦历史。对称的交替分离轨道可用分离角作参数。法向分段传递，切向周期打靶。周期映射的六个乘子来自法向和切向两个对角块，谱半径小于 1 表示该子空间内渐近稳定。每周期每个接头分离一次是这里的轨道假设。两模态的折叠边界不能套到 24 模态、16 点或所有节径扰动上。

### 自激振动的单独对照

[2014 极限环算例](../papers/2014_flutter_sensitivity/fem.py) 去掉周期外力，只保留第一轴向开口模态和恒法载摩擦。设净负阻尼比 $\gamma=\zeta_a-\zeta_s>0$。若接头相对位移为 $x=A\cos\omega t$，每周期供能与宏滑耗能满足

$$
2\pi\gamma M\omega_0\omega A^2=4\mu p[A-\mu p/k_t]_+.
$$

用切向力余弦分量修正频率，联立功平衡求两条极限环。对照独立的粘着和滑移分段时域解，并在峰值截面扰动检查稳定性。$\gamma$ 是假设参数，未用气动数据标定。这里的 $A$ 是相对位移的一阶幅值。

## 如何读结果

| 条件 | 计算结果 | 判断范围 |
|---|---|---|
| 同一预压 2.276475 N，H3 | $\mu=0,0.1,0.3,0.6$ 时首峰依次为 52.31、23.42、6.78、8.91 µm | 峰频也改变，各工况在自身峰处比较 |
| 固定 $\mu=0.30$，每档重新寻优 | H3、24 模态与 H15、48 模态分别得 2.2765、2.2460 N | 最小峰高只差约 0.03%，最优预压却相差约 1.34% |
| 2800 Hz，0.105 N，双切向 H5 | 单点与 16 点轴向基幅约 4.02816、4.02818 µm，后者 4 点分离 | 面平均会漏掉外沿的局部开离 |
| 3240 Hz，0.31 N，24 模态 H5 | 接头法向基幅 1.568、3.168、19.291 µm | 三个校正交点不保证解集完备 |
| 同一频率与预压，两模态打靶 | 三解的最大乘子模约 0.983、1.068、0.983 | 中间支失稳，两侧稳定。该模型的失稳由法向开闭主导 |

## 逐篇入口

- [2010　从八叶整盘到接头柔度](../papers/2010_reduced_frf/README.md)
- [2003　单独改变摩擦系数，观察粘滑与分离](../papers/2003_friction_interface/README.md)
- [2004　固定频率，直接延拓接头预压](../papers/2004_direct_parameters/README.md)
- [2006　频响曲线和受迫共振峰轨迹](../papers/2006_direct_resonance/README.md)
- [2011　联合改变摩擦系数和预压，检验最优点收敛](../papers/2011_multiparametric_peaks/README.md)
- [2011　外力输入如何分配到结构阻尼和摩擦](../papers/2011_flutter_energy/README.md)
- [2014　取消外力，检查摩擦能否限制自激振幅](../papers/2014_flutter_sensitivity/README.md)
- [2005　哪个参数最影响定频振幅](../papers/2005_response_sensitivity/README.md)
- [2008　让峰频随参数移动，再求峰值导数](../papers/2008_peak_sensitivity/README.md)
- [2009　间隙、过盈与同频三解](../papers/2009_peak_sensitivity/README.md)
- [2016　三条周期解的稳定性与独立打靶验证](../papers/2016_periodic_stability/README.md)
- [2017　接近折叠时，稳定指标怎样变化](../papers/2017_stability_sensitivity/README.md)
- [2018　追踪频率与预压平面上的失稳边界](../papers/2018_instability_boundary/README.md)
- [2001　穷举四高四低的叶冠预压排列](../papers/2001_worst_mistuning/README.md)
- [2004　给八个接头不同的预压](../papers/2004_mistuned_contacts/README.md)
- [2017　从一个接头的扰动到八片叶片的响应](../papers/2017_mistuning_sensitivity/README.md)
- [2007　分离附近，线性误差传播还可靠吗](../papers/2007_stochastic_response/README.md)
- [2009　响应峰和最弱稳健性是否重合](../papers/2009_response_robustness/README.md)
- [2019　整体响应接近时，局部接触会不会不同](../papers/2019_anisotropic_response/README.md)
- [2022　增大激励，寻找首次分离与直流偏移](../papers/2022_contadyn_validation/README.md)

## 对照边界

保留 [原文目录](../papers/catalog.csv) 的复算状态。会议稿和期刊版不算独立验证。没有原始工业输入时，只检验方程、定性趋势和数值一致性。本专题没有给出气动耦合叶盘、旋转台架、实测摩擦反演、微凸体、叶根微滑与静压不确定性、单晶取向或机匣碰摩的试验结论。自发对称性破缺和完整孤立支搜索也未由这里的三解证明。
