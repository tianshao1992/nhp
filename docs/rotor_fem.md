# 从一个公开扇区到 18 叶整盘

[有限元接口](fem.md) · [网格读取](../research/full_annulus/academic.py) · [装配程序](../research/cuda_fem/benchmark.py) · [三端实测与叶冠对比](../research/benchmarks/README.md) · [整盘与摩擦试算](../research/cuda_fem/run.py)

**先确认两条路径装配了同一结构，再验证降阶保留了需要的物理响应。** 本例用 Academic Rotor 的公开扇区建立静止、调谐的整盘，独立检验矩阵、模态、测点响应与非线性求解。原网格没有叶冠摩擦副，最后一步使用人为定义的相邻叶片连接。

## 运行

在仓库根目录执行。默认使用 scikit-fem 和 SciPy，支持无 CUDA 的计算机。

```bash
python -m pip install -e ".[fem]"
python -m research.full_annulus.academic --download
python -m research.cuda_fem.benchmark
python -m research.cuda_fem.run
```

比较 Warp CPU 与 GPU 装配可安装 `.[fem,warp]`。同时使用 cuDSS 的 CUDA 13 环境可运行

```bash
python -m pip install -e ".[fem,warp,cuda]"
python -m research.cuda_fem.benchmark --warp --repeat 11
python -m research.cuda_fem.run --compare
```

[原论文](https://doi.org/10.1098/rspa.2021.0833)研究随机失谐。这里取均匀材料，采用 [Zenodo 归档](https://doi.org/10.5281/zenodo.5985624)内的 `Blade.xlsx`，工作簿与 [Dryad 网格](https://doi.org/10.5061/dryad.crjdfn360) 的 SHA-256 一致。`--download` 只将已校验的压缩包存入本地 `research/full_annulus/results/academic/`，不执行 MATLAB 代码。已有文件时三个命令均支持 `--file path/to/Blade.xlsx` 或相同版本 ZIP。装配对照表写入 `research/cuda_fem/results/`。

## 1　相同单元，三种装配

材料 $E=210$ GPa，$\nu=0.3$，$\rho=7800$ kg/m³。一个扇区有 1,236 个有效节点和 4,467 个线性四面体，一致质量为 16.318960 kg。scikit-fem 和 Warp 使用相同的 [assemble_t4](../nhp/fem/assembly.py) 接口。另用[专用 NumPy 单元矩阵](../research/full_annulus/assembly.py)独立复核。

重复装配的中位耗时依次为 scikit-fem 436.46 ms、专用 NumPy 52.10 ms、Warp CPU 103.99 ms 和 Warp CUDA 11.19 ms。对照了质量、刚度、四阶频率和 140 Hz 复响应。包含约束和线性求解时，Warp CUDA 相对 scikit-fem 的加速从 39.00 倍降到 2.98 倍。[完整测量条件及逐项误差](../research/benchmarks/README.md)。材料与网格固定时，扫频期间可直接复用矩阵。

## 2　整盘和节径互验

每扇区固定内孔的 29 个节点。左右各 79 个切面自由节点，旋转后按原表行号直接配对，最大错位约 193 mm。用主面三角形插值并旋转位移，几何偏差降至约 1.94 μm。切面传递连续位移，不能用作有间隙的摩擦面。

设 $u_s=T_0q_s+T_1q_{s+1}$。对 $A\in\{M,K\}$，实整盘有 18 个对角块 $D$ 与相邻块 $B$，并首尾相接。令节径为 $h$，$\phi=2\pi h/18$，得到

$$
D=T_0^TAT_0+T_1^TAT_1,\quad B=T_0^TAT_1,\quad
A_h=D+e^{-i\phi}B+e^{i\phi}B^T.
$$

每扇区保留 3,384 个方程，整盘共 60,912 个。节径 2 时，整盘与节径矩阵作用在同一行波上的相对差小于 $4\times10^{-16}$。三种实现的前四阶频率均为 150.6578、563.6681、856.3056 和 1167.6926 Hz，最大相对频差约 $2.7\times10^{-12}$。交换主从面后首阶变为 150.6561 Hz，说明几何插值方向对本例频率的影响大于装配后端的差异。

## 3　保留接触点，校核动态柔度

每扇区保留原节点 459 在局部 $x,z$ 方向的两个坐标，合计 36 个。另保留 18 个固定界面模态。用 [Craig–Bampton 降阶](fem.md) 比较基础模型和增加惯性修正的模型。取 $C=4M$，频率 140 Hz，节径 2，行波载荷分量为 $(1,0.1)$ N。线性参照值来自 3,384 维完整节径方程，比较第 0 扇区两个保留坐标的复响应。

| 维数 | 无接头线性测点相对误差 | 加摩擦后首个坐标基波幅值 μm | Newton 校正次数 |
|---:|---:|---:|---:|
| 54 | 4.61% | 0.679214 | 4 |
| 90 | 3.16e-6 | 0.686761 | 4 |

相邻叶片用 [BladeFriction](../nhp/models/blade.py) 连接，设 $k_t=10^6$ N/m，$k_n=2\times10^6$ N/m，$N_0=1$ N，$\mu=0.3$，角度 $45^\circ$。保留直流和基频，使用 128 个相位点及采样解析切线。对比全部 36 个坐标的 Fourier 系数，CPU 和 GPU 辅助路径的相对差均小于 $3\times10^{-11}$。带接头的结果仅检查两条实现的一致性，尚无全阶非线性参考解。

上述带接头的独立试算中，静力、惯性修正与模态求解合计约 16.05 s（SuperLU）和 2.93 s（cuDSS 辅助）。两者使用不同的稀疏分解，ARPACK 仍在 CPU 迭代。投影和降阶后的 PyTorch Newton 都在 CPU 上运行。90 维非线性校正约 0.12 s。只验证了这一个频点，尚需在工作转速下验证预载、真实叶冠几何、各次谐波与频带内的降阶误差。
