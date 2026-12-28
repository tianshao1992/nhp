# Rotor 67 的热态 EO2 频率为什么相差 1.44 Hz？

在同一份 TD-45 网格上，原模型的第一支 EO2 频率是 **524.138 Hz**。逐项核对叶根约束、旋转后的材料刚度及实际积分规则，得到 **522.69443 Hz**。这个数值落在 [ANSYS 2025 R1 表 45.3](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecmistuningresults.html) 给出的 522.69 和 522.70 Hz 模态对之间。两次计算的特征方程相对残差都约为 $2\times10^{-9}$。因此，即使代数方程已解得很准，仍要核对构造方程时的物理假设。

这项核验针对**预应力调谐扇区**。表 45.3 是公开的数值算例，未提供各模态向量。频率相合不能证明振型、逐叶受迫响应、气动反馈或局部接触应力全部正确。[522.76 Hz 柱图](rotor_reference.md) 是一个外力频点，应与这里的固有频率分开。

[扇区入口](rotor_steady.py) · [分块装配](spin_batch.py) · [单元积分](td45_quadrature.py) · [体插值](rotor_tie.py) · [静力与切线测试](../../tests/test_spin_batch.py) · [扇区测试](../../tests/test_rotor_steady.py)

## 1　先把工作点固定

[官方输入目录](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecmistuninginput.html) 与[本仓库读取说明](../full_annulus/td45.md)给出了获取方法。使用者应先核实自己使用原包的权限。算例、网格和压力数据的权利归其各自所有者。本仓库只提供自主实现、核对方法和必要摘要，不分发原包、厂商图表或求解结果。以下实验只读本地原包并校验版本，未执行任何厂商脚本，也没有运行 MAPDL 或 CFX。

单扇区 12,373 个节点、37,119 个位移自由度。两个周期边各 539 个节点，轮毂内孔 368 个节点全约束。叶根 189 个节点与盘面绑定后，独立自由度为 33,960。叶片和轮盘同为各向同性材料，$E=220$ GPa、$\nu=0.3$、$\rho=7840$ kg/m³。绕全局 $Z$ 轴以 $\Omega=1680$ rad/s 旋转，从 22 °C 升至 50 °C，$\alpha=1.2\times10^{-5}$ K⁻¹，自由热应变为 $3.36\times10^{-4}$。

按节点记 $P=\mathrm{diag}(1,1,0)$，令 $S_\Omega=\Omega^2 MP$，静力约束映射 $T=T_0+T_1$。初始坐标 $X$ 和位移 $u$ 均在全局笛卡尔坐标系。静力无外部谐波压力，求解

$$
T^T\left[f_{\mathrm{int}}(u,\alpha\Delta T)-S_\Omega(X+u)\right]=0,
\qquad K=K_{\mathrm{int}}(u)-S_\Omega .
$$

这里的 $-S_\Omega$ 表示离心载荷随位移改变产生的旋转软化，参见[理论手册第 3.5 节](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_thry/thy_geo4.html)。脚本按静平衡后的小扰动计算，无陀螺项。原包以十个静力子步线性提升角速度。默认实现用两个增量线性提升离心加速度和温升。独立对照改用十步角速度斜坡和中点客观应变增量，得到 522.694430 Hz，与两步总对数应变相差约 0.000001 Hz。这一联合检查只针对当前弹性、固定绑定和最终工作点，不能推及有滑移或材料记忆的加载历史。

## 2　为什么必须检查约束和单元设置

### 叶根的力臂

[接触技术指南第 10.1 节](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_ctec/Hlp_ctec_solsol.html#ctec_dofusedmpc)表明，原包的 CONTA174 选择永久绑定、MPC、节点检测和靶面法向。对称定义只保留一个方向。靶面 TARGE170 采用投影式平移约束。此 MPC 设置下不能把输入中的接触因子换算成叶根罚弹簧。初始几何偏差也不代表工作间隙或预压力。

原 Q8 面插值令叶根节点 $X_b$ 跟随垂足 $p$。若有偏差，刚体微转 $\delta\theta$ 会产生位移误差 $\delta\theta\times(X_b-p)$。指南特别指出，有几何偏差时约束还可包含靶面下方的体单元节点。因此先按法向投影定位盘面，再在它唯一相邻的 H20 中反解

$$
X_b=\sum_{a=1}^{20}N_a(\xi_b)X_a,
\qquad
u_b=\sum_{a=1}^{20}N_a(\xi_b)u_a.
$$

189 个点对应 41 个盘面。参考坐标再现的最大误差由 Q8 的 442.44 µm 降到 $10^{-15}$ m 以下。体插值的形函数之和为 1，并能准确再现线性坐标场，由转置回传的节点力同时保留合力和力矩。单位立方体上最大外推距离约为边长的 12.6%。程序对超过 25% 的外推、非正雅可比或无唯一相邻单元报错。25% 是本实现的保护阈值，不能据此推断厂商内部搜索参数。这里采用叶侧从属和固定参考投影。未取得原程序激活的接触对与约束系数。

### 满积分为什么没能消除误差

扇区文件第 6 行和整盘文件第 7 行都启用了 [ETCONTROL 的 SET 模式](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_cmd/Hlp_C_ETCONTROL.html)。虽然实体定义中明确选择了满积分，程序仍可在求解时重置选项。[单元手册表 5.4](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_elem/Hlp_E_AutoSelectElems.html)对这一线弹性 SOLID186 模型指定 KEYOPT(2)=0。原包中没有会触发表中例外的耦合场单元。依据文档保留两组独立设置。没有厂商运行日志确认最终选项。

| 规则 | H20 刚度、应力刚度和热载荷 | H20 一致质量 | 退化 W15 刚度与质量 |
|---|---:|---:|---:|
| `auto=False`，显式满积分 | 14 | 14 | 9 |
| `auto=True`，自动选择，默认 | 8 | 14 | 9 |

[理论手册第 13.186.1 节](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_thry/thy_el186.html)及[表 12.9](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_thry/thy_et1.html)说明了砖单元的 14 点规则。它在八个角方向和六个面心方向布点，满足五次多项式矩。默认刚度用 $2^3$ 个高斯点。叶片含 1,080 个砖和 60 个退化棱柱，盘体有 700 个砖。棱柱按 15 节点三角柱显式处理，三角形三点乘轴向三点。单元质量矩阵可为半正定，低阶积分也可能出现零能模式，移植到别的网格前需重新检查约束、秩和低阶模态。

## 3　转动后怎样计算刚度

`law="green"` 使用总拉格朗日形式。令 $F=I+\nabla_X u$，从 Green 应变减去热应变，计算第二类 Piola 应力和一致切线。此路径与原 [finite_spin.py](finite_spin.py) 的物理公式相同，便于用中心差分验证。

`law="log"` 采用当前构形。令 $V=(FF^T)^{1/2}$，$g_a=\nabla_xN_a$，$dv=\det(F)\,dV_0$，得到

$$
\sigma=C:(\log V-\alpha\Delta T I),\qquad
f_a=\int \sigma g_a\,dv.
$$

用总对数应变近似[理论手册第 3.2 节](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_thry/thy_geo1.html)所述的增量应变。它适合这里小弹性应变的工况。对增量位移 $q$ 和试位移 $v$，令 $e(q)=\mathrm{sym}(\nabla_x q)$。参考[第 3.6.2 节式 3–98](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_thry/thy_geo5.html)的 Jaumann 率，采用以下两个对称项

$$
v^T K_{\mathrm{int}}q =
\int e(v):C:e(q)\,dv+
\int \sigma_{ij}\left(
\frac{\partial v_k}{\partial x_i}\frac{\partial q_k}{\partial x_j}
-2 e_{ik}(v)e_{kj}(q)\right)dv .
$$

式 3–98 与紧随其后的 3–99 在最后一个应变乘积前分别显示 2 和 1。为避开歧义，单测从 $L=\nabla_x q$、$W=(L-L^T)/2$ 构造独立的 Cauchy 应力率 $\dot\sigma=C:e(q)+W\sigma-\sigma W$，再对固定当前积分体积下的虚功做差分。这个推导支持系数 2。对同一满积分、体插值状态，分别取 0、1、2 时，首频约为 523.316、523.135、522.953 Hz。该系数由应力率选择，未根据公开频率拟合。

这里舍弃了 $\int(\sigma:e(v))\,\mathrm{div}(q)\,dv$ 这一非对称体积变化项。故该空间切线是对称近似，不等于总对数应力残差的精确雅可比。上述单测检查所选应力率下的对称项。对于大弹性变形、塑性、非保守随动力或稳定性边界，需要单独核验材料更新和非对称项。

## 4　同一物理扇区的逐项对照

按 $T_n=T_0+\exp(-2\pi i n/22)T_1$，取 $n=-2$ 与整盘正向 EO2 一致。以下频率直接求解 $T_n^H K T_n z=\lambda T_n^H M T_n z$，$f=\sqrt{\lambda}/(2\pi)$。没有使用缩减基、扫频曲线或气动反馈来定位固有频率。

| 工况 | 固有频率 Hz | 相邻变化 Hz |
|---|---:|---:|
| 早期 TL，Q8，所有单元按 H20 处理，刚度 8 点、质量 27 点 | 524.137853 | — |
| 显式满积分、W15，保持 TL 和 Q8 | 524.402246 | +0.264393 |
| 只把 Q8 换为体插值 | 523.916032 | −0.486215 |
| 只换当前构形和对数应力模型 | 522.952880 | −0.963151 |
| 只把 H20 刚度规则改为自动选择 | **522.694429** | **−0.258451** |

第一步同时改变三项离散设置。拆分检查时，先只改刚度为 14 点得到 524.402293 Hz，再改质量为 14 点得到 524.402295 Hz，最后显式处理 W15 得 524.402246 Hz。另以 27 点张量积刚度、27 点质量并保留原退化处理，得到 524.402096 Hz。因此此网格第一支 EO2 上，积分差异主要来自刚度。该判断不自动适用于高阶模态。

默认扇区最大静位移约 2.752 mm。以投影后离心载荷为分母，独立静力相对残差约 $3.4\times10^{-11}$。频率表仅精确到 0.01 Hz，程序打印的额外位数用于复算。叶片切线在同一平衡位移上单独组装，不包含盘体和旋转软化。总矩阵应满足 $K=K_b+K_d-S_\Omega$。这只定义了固定工作点上的刚度扰动，失谐时若要改变预应力，还需重新求静平衡。

## 5　复算单扇区

在仓库根目录安装含 `fem` 的依赖并配置原包。下面的 PowerShell 命令固定单线程。默认路径是 `research/full_annulus/results/td45/td-45.zip`，也可通过 `NHP_TD45` 指定。默认求解器为 SciPy，本次使用可选的 PARDISO，配置成功后可设 `$env:NHP_TD45_SOLVER="pardiso"`。

```powershell
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
$env:NHP_TD45_STEADY="1"
python -m unittest discover -s tests -p test_spin_batch.py -v
python -m unittest discover -s tests -p test_rotor_steady.py -v
```

以下四组分别重建扇区，检查上表后四行。打印的静力迭代残差以该增量初始残差、载荷范数及 1 三者的最大值归一，与上文独立复核的分母不同。

```python
import os

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from research.full_annulus import td45
from research.mistuning import prestress, rotor_steady

path = os.getenv("NHP_TD45", td45.DEFAULT)
solver = os.getenv("NHP_TD45_SOLVER", "scipy")

def check(law, solid, auto):
    part, delta, state = rotor_steady.operating_point(
        path, solver=solver, law=law, solid=solid, auto=auto, return_state=True
    )
    t = part.trace(-2, len(delta))
    k, m = (t.conj().T @ a @ t for a in (part.k, part.m))
    with prestress.factor(k, solver) as solve:
        inv = LinearOperator(k.shape, matvec=solve, dtype=k.dtype)
        eig, v = eigsh(k, 1, m, sigma=0.0, OPinv=inv, tol=1e-10,
                       v0=np.random.default_rng(10).normal(size=k.shape[0]))
    residual = np.linalg.norm(k @ v - (m @ v) * eig) / np.linalg.norm(k @ v)
    print(law, solid, auto, np.sqrt(eig[0]) / (2*np.pi),
          state.history[-1][-1], residual, flush=True)

check("green", False, False)
check("green", True, False)
check("log", True, False)
check("log", True, True)
```

## 6　加速只改变装配次序

原实现对每个积分点分别生成所有 $60\times60$ 单元项。新实现缓存参考梯度与节点对，按 64 个单元分块，先用矩阵乘法归并高斯点

$$
A_{ai,bj}=\sum_q w_q h_{ai}(q)h_{bj}(q),\qquad
K^{(1)}_{ai,bj}=\lambda_L A_{ai,bj}+\mu A_{aj,bi}.
$$

$\lambda_L,\mu$ 是 Lamé 常数。总拉格朗日中 $h_a=F\nabla_XN_a$。其余几何项也先缩并积分点轴，再以节点对为索引散装 $3\times3$ 块。更改网格、参考坐标、材料或积分规则后必须重新构造缓存。

计时固定在早期 TL、Q8 约束、原始积分规则和相同热态终点。机器为 Intel Core Ultra 9 290HX Plus，Python 3.11、NumPy 2.4.6、SciPy 1.17.1、scikit-fem 12.0.2。预热一次，交替顺序测五次，计时含全扇区内力和稀疏刚度组装。缓存初始化单列，未计入每次调用。

| 方法 | 最短 / 中位 / 最长 s | 与原刚度 / 内力的相对差 |
|---|---|---|
| 逐积分点 | 4.014 / 4.072 / 4.384 | 基准 |
| 缓存与分块 | 0.405 / 0.494 / 0.576 | $1.42\times10^{-16}$ / $5.30\times10^{-16}$ |

中位加速约 **8.24 倍**，一次性缓存约 0.137 s。该对照进程的峰值工作集约 748 MiB。完整静力计入线性求解后，独立各运行一次约 64.3 和 20.5 秒，尚无重复计时统计。这里没有测 GPU 或整环加速。后续扩大模型时还需估算梯度缓存、节点对及稀疏分解的内存。

```python
import os
from time import perf_counter

import numpy as np
from scipy.sparse.linalg import norm

from research.full_annulus import td45
from research.mistuning import finite_spin, rotor67, spin_batch

path = os.getenv("NHP_TD45", td45.DEFAULT)
solver = os.getenv("NHP_TD45_SOLVER", "scipy")
x, cells, faces, groups, *_ = rotor67.inputs(path)
mat = dict(young=220e9, poisson=0.3)
t0, t1 = rotor67.constraints(x, faces[0], faces[2], *groups)
m = rotor67.assemble_h20(x, cells, density=7840, **mat).M
thermal = 28 * 1.2e-5
start = perf_counter()
batched = spin_batch.Tangent(x, cells, **mat)
print("cache [s]", perf_counter() - start)
state = spin_batch.equilibrium(
    batched, m, t0+t1, speed=1680.0, thermal=thermal, solver=solver
)
u = state.displacement
times = {False: [], True: []}
for i in range(6):
    for fast in ((False, True) if i % 2 else (True, False)):
        tic = perf_counter()
        if fast:
            k, f = batched(u, thermal)
        else:
            k0, f0 = finite_spin.tangent(x, cells, u, thermal=thermal, **mat)
        if i:
            times[fast].append(perf_counter() - tic)
    errors = norm(k-k0)/norm(k0), np.linalg.norm(f-f0)/np.linalg.norm(f0)
    assert max(errors) < 1e-12
print("relative K, f", errors)
for fast, samples in times.items():
    print(fast, np.percentile(samples, [0, 50, 100]))
print("assembly speedup", np.median(times[False])/np.median(times[True]))
```
