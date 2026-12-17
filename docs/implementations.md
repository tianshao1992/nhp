# 从开源实现看非线性谐波平衡的程序设计

[首页](../README.md) · [本库设计](architecture.md) · [算法](algorithms.md) · [接触积分实验](notebooks/01_gap_integration.ipynb)

第一次建模先看 **NLvib 和 tmdsimpy**。排查接触收敛先看局部力的采样与状态更新，分析失稳再比较 Hill 谱与单周期映射。 下表的源码链接固定到检索时的提交。右栏是本项目的设计判断，包含后续扩展建议。没有运行这些外部项目，不能据此比较速度、收敛上限或复现精度。

## 最小入口如何覆盖多自由度系统

```python
# 概念示例，假定已定义 K、C、M、fl 和 fn
model = Model(K=K, C=C, M=M)
problem = HarmonicBalance(model, fl, fn, HBConfig(harmonics=3))
curve = FrequencySweep(start=1, stop=2).solve(problem)
```

```text
结构 K、C、M      外载 fl(ω)        非线性力 fn
       ↓              ↓                  ↓
   线性动力刚度     激励系数       局部运动 → 力 → 投影
       └──────────────┴──────────────────┘
                      ↓
              平衡残差 R 和切线 J
                      ↓
            定频校正、延拓、直接寻峰
                      ↓
            已接受点 → 灵敏度与稳定性
```

- 物理参数归模型与力律。`HBConfig` 表达谐波截断等离散选择，扫频范围归分析任务。同一物理模型可改变阶数或复用到不同的分析。
- `fl` 表示已知外激励，`fn` 表示依赖运动的非线性力。等式按 $R=A(\omega)q+F_N-F_L=0$ 组装。转子不平衡载荷 $F_L=\omega^2 U$ 的频率偏导为 $2\omega U$，在 $R_\omega$ 中带负号。
- 局部力、投影和求解分开后，可以固定微分后端比较采样与事件积分，也可以固定积分方式比较自动与解析微分。一次只改一个条件，才能定位误差来源。

## 按计算问题选参考实现

### 从结构矩阵到谐波残差

| 项目与源码 | 源码中的做法 | 对 `nhp` 的取舍 |
| --- | --- | --- |
| **NLvib** · MATLAB · [模型](https://github.com/maltekrack/NLvib/blob/c7e90068784cf498a45542521a9a1489fd659420/SRC/MechanicalSystems/MechanicalSystem.m#L53-L82)、[三自由度算例](https://github.com/maltekrack/NLvib/blob/c7e90068784cf498a45542521a9a1489fd659420/EXAMPLES/07_multiDOFoscillator_multipleNonlinearities/multiDOFoscillator_multipleNonlinearities.m#L38-L86)、[残差](https://github.com/maltekrack/NLvib/blob/c7e90068784cf498a45542521a9a1489fd659420/SRC/HB_residual.m#L126-L140) | `M, D, K`、一阶激励、多个非线性元件分开传入。一个算例同时包含 Jenkins 元件、立方弹簧和间隙。 | 教学入口直接展示物理量。新增力律放在力元模块，避免不断扩展残差函数内的 `switch`。 |
| **tmdsimpy** · Python · [力元注册](https://github.com/tmd-lab/tmdsimpy/blob/28a3ec711fda5e244441848a33663d74d6e7ed66/tmdsimpy/vibration_system.py#L42-L78)、[力及切线叠加](https://github.com/tmd-lab/tmdsimpy/blob/28a3ec711fda5e244441848a33663d74d6e7ed66/tmdsimpy/vibration_system.py#L369-L396)、[组装](https://github.com/tmd-lab/tmdsimpy/blob/28a3ec711fda5e244441848a33663d74d6e7ed66/tmdsimpy/vibration_system.py#L467-L481) | 支持多个力元，分别累加 $F_N,\partial_q F_N,\partial_\omega F_N$。只求残差时可跳过梯度。 | 线搜索可只算残差。若以后加入速度型力，必须计入 $\partial_\omega F_N$，否则定频结果可能正确而峰频导数偏差。 |
| **NLvib-py** · Python · [矩阵校验](https://github.com/julianjurai/NLvib-py/blob/64ad450cf876f8f2f441d510f41474269260afee/src/nlvib/systems/base.py#L90-L115)、[HB 方程](https://github.com/julianjurai/NLvib-py/blob/64ad450cf876f8f2f441d510f41474269260afee/src/nlvib/solvers/harmonic_balance.py#L461-L498) | 系统入口使用 CSR，HB 向量长度为 $n(2H+1)$，分开计算线性项、激励和 AFT。 | 稀疏读入与求解器内存要分开估计。跨库比较需先去掉本项目的直流正弦占位，核对正弦符号与排序。 |
| **mousai** · Python · [频域残差](https://github.com/josephcslater/mousai/blob/b15840bfa1e0209a6f680b62196a43e86b125557/mousai/har_bal.py#L561-L618) | 可接受一阶或二阶时域函数，逐点求导数或加速度，再变换残差。 | 适合快速核对方程。结构矩阵已知时，按阶直接组装线性块，省去每个时刻调用 Python 函数。 |
| **HarmonicBalance.jl** · Julia · [慢流与 Fourier 投影](https://github.com/QuantumEngineeredSystems/HarmonicBalance.jl/blob/d4e90b735b2e5083d5e1b85aed2c0d758b8954e6/src/HarmonicEquation.jl#L481-L497)、[适用条件](https://github.com/QuantumEngineeredSystems/HarmonicBalance.jl/blob/d4e90b735b2e5083d5e1b85aed2c0d758b8954e6/src/HarmonicEquation.jl#L505-L531) | 将谐波假设代入符号方程，形成慢流方程。代码明确说明非多项式项可能在投影中丢失。 | 适合校核光滑多项式的谐波系数。含开闭、粘滑历史的力需要另外处理状态切换。 |

### 接触、微分与延拓

| 项目与源码 | 源码中的做法 | 对 `nhp` 的取舍 |
| --- | --- | --- |
| **hb-ad** · PyTorch · [整体残差](https://github.com/shuizidesu/hb-ad/blob/62e3fa1ff3982b414b80edca6315b1541ae5aa79/example_aero_engine.py#L127-L144)、[延拓](https://github.com/shuizidesu/hb-ad/blob/62e3fa1ff3982b414b80edca6315b1541ae5aa79/example_aero_engine.py#L201-L245)、[另一转子算例](https://github.com/shuizidesu/hb-ad/blob/62e3fa1ff3982b414b80edca6315b1541ae5aa79/example_rotor_SFD.py#L226-L270) | 时域构造整个残差，`rfft` 后用 `jacrev` 求切线。两个示例各自实现了 SVD 初始切向与校正循环。 | 保留自动微分的易读性，线性项显式计算，各算例复用求解器。若网格已漏检接触，AD 只能求出该离散残差的导数。 |
| **tmdsimpy** · JAX · [摩擦限幅](https://github.com/tmd-lab/tmdsimpy/blob/28a3ec711fda5e244441848a33663d74d6e7ed66/tmdsimpy/jax/nlforces/elastic_dry_fric_2d.py#L589-L599)、[法向力与两周期循环](https://github.com/tmd-lab/tmdsimpy/blob/28a3ec711fda5e244441848a33663d74d6e7ed66/tmdsimpy/jax/nlforces/elastic_dry_fric_2d.py#L773-L798)、[局部微分](https://github.com/tmd-lab/tmdsimpy/blob/28a3ec711fda5e244441848a33663d74d6e7ed66/tmdsimpy/jax/nlforces/elastic_dry_fric_2d.py#L725-L733) | 先求法向力，再用上一步切向力与相对位移增量更新滑块，局部 AFT 用 `jacfwd`。 | 内状态属于力元。两周期更新是该力律的实现选择，新增历史力仍需独立验证周期闭合。 |
| **harmonicbalance** · Python · [割线预测与球面校正](https://github.com/milanofthe/harmonicbalance/blob/52a70404f1ea769e59b6c9e835a6ae2b01d321df/harmonicbalance/predictorcorrector.py#L73-L135) | 相邻两点确定方向，按指定弦长作预测并校正。 | 便于解释折返。位移与频率量纲不同，统一归一化后再定义步长。 |
| **BifurcationKit.jl** · Julia · [加权弧长](https://github.com/bifurcationkit/BifurcationKit.jl/blob/6be2e6481836ddc7962d9f7aa625d507393d274f/src/continuation/Palc.jl#L38-L88)、[导数接口](https://github.com/bifurcationkit/BifurcationKit.jl/blob/6be2e6481836ddc7962d9f7aa625d507393d274f/src/Problems.jl#L90-L111) | 将加权内积、增广线性求解器与问题导数分离，可提供方向导数与伴随算子。 | 校正器依赖残差与切线。保留将来引入矩阵向量乘积的空间，小问题无需注册整套高阶算子。 |
| **pyleap** · Python · [近周期 Fourier 矩阵](https://github.com/gomar/pyleap/blob/7f4a0de5c6fe2651f4afbbce3b35b28f4e334013/pyleap/HbComputation.py#L49-L85) | 由频率与采样时刻构造复指数矩阵，显式估计条件数。 | 多频扩展要检查基函数相关性。即使变换矩阵条件良好，仍可能漏掉窄接触窗。 |

### 寻峰、灵敏度与稳定性

| 项目与源码 | 源码中的做法 | 对 `nhp` 的取舍 |
| --- | --- | --- |
| **HarmLAB** · MATLAB · [优化求解器](https://github.com/alxhslm/HarmLAB/blob/86e8ca2102254aa29712506317426153076b39d6/Functions/hbm_res.m#L54-L73)、[目标与约束](https://github.com/alxhslm/HarmLAB/blob/86e8ca2102254aa29712506317426153076b39d6/Functions/hbm_res.m#L109-L155)、[广义特征值](https://github.com/alxhslm/HarmLAB/blob/86e8ca2102254aa29712506317426153076b39d6/Utilities/hbm_floquet.m#L23-L50) | 把频率和响应一起作为优化变量，以 HB 平衡为约束，单独提供目标梯度与约束 Jacobian。 | 多个约束或多目标设计可参考。单条共振峰轨迹可直接联立平衡与驻值方程，另验曲率和分支归属。 |
| **pyvib** · Python · [分支检测](https://github.com/pawsen/pyvib/blob/3fd96436ef9f27c2743b11aa55f2fd1b713fbe10/pyvib/hb/hb.py#L377-L405)、[Hill 谱筛选](https://github.com/pawsen/pyvib/blob/3fd96436ef9f27c2743b11aa55f2fd1b713fbe10/pyvib/hb/stability.py#L120-L135) | 按虚部绝对值选出 $2n$ 个指数，以最大实部判断稳定性。 | 这是截断谱的筛选规则。临界附近应增加谐波阶数、跟踪相邻点模态，复核稳定性是否改变。 |
| **HBSS_Cont** · MATLAB · [传递函数残差](https://github.com/dario-anastasio/HBSS_Cont/blob/4b77f534a1eafae48b347a85805650845dce8cca/src/hbss_residual.m#L16-L38)、[单周期矩阵](https://github.com/dario-anastasio/HBSS_Cont/blob/4b77f534a1eafae48b347a85805650845dce8cca/src/hbss_stability_monodromy.m#L77-L115) | 各阶用频响函数算目标响应。在时域用各步 Jacobian 的二阶指数近似连乘，再求 Floquet 乘子。 | 可作独立核验思路。大刚度下需减小时间步、核对传播误差。粘滑力还需把滑块状态及切换条件纳入扰动。 |
| **TorchOpt** · PyTorch · [根的反向微分](https://github.com/metaopt/torchopt/blob/960fb0aa53f27bad1af0bdf018b5ad4be077949a/torchopt/diff/implicit/decorator.py#L107-L159) | 用向量–Jacobian 乘积解转置系统，再求参数方向上的梯度。 | 参数多、目标少时，伴随法可避免逐个计算完整状态灵敏度。 |
| **JAXopt** · JAX · [反向](https://github.com/google/jaxopt/blob/1fbc5e14d8ddff9187672d889aab32560cc8acd7/jaxopt/_src/implicit_diff.py#L56-L77)、[正向](https://github.com/google/jaxopt/blob/1fbc5e14d8ddff9187672d889aab32560cc8acd7/jaxopt/_src/implicit_diff.py#L94-L121) | 把求根和根的隐式微分分开，线性求解器可替换。 | 以收敛解处的切线求导。折返点附近先检查切线是否奇异。 |

## 三个值得单独验证的边界

**大刚度与分离。** 取 $f_n=k[x-g]_+$。如果所有采样点都满足 $x_j<g$，离散平均力和局部切线都为零。真实接触窗即使短于采样间隔，也可能有显著的力积分。[NLvib 的等距采样](https://github.com/maltekrack/NLvib/blob/c7e90068784cf498a45542521a9a1489fd659420/SRC/HB_residual.m#L176-L185)与[Jenkins 更新](https://github.com/maltekrack/NLvib/blob/c7e90068784cf498a45542521a9a1489fd659420/SRC/HB_residual.m#L251-L295)可以帮助理解这种离散过程。验证时先固定同一组 $q$，比较事件法和逐步加密网格得到的平均力，再比较求解后的平衡残差。发生擦碰、事件合并或滑移反向时，原状态序列的切线可能失效。

**有限元降阶后的接触位置。** [tmdsimpy 的局部提取与回装](https://github.com/tmd-lab/tmdsimpy/blob/28a3ec711fda5e244441848a33663d74d6e7ed66/tmdsimpy/nlforces/nonlinear_force.py#L253-L302)用两个映射，[NLvib 的凝聚算例](https://github.com/maltekrack/NLvib/blob/c7e90068784cf498a45542521a9a1489fd659420/EXAMPLES/12_condensationToLocalNonlinearity/HB_residual_nlred.m#L61-L90)直接在局部自由度形成残差。对物理位移 $x=Vz$，若接触相对运动 $u=Bx$，在虚功一致条件下有

$$
u=(BV)z,\qquad f_r=(BV)^T f_c,\qquad K_{c,r}=(BV)^T K_c(BV).
$$

例如两个节点之间的弹簧取 $B=[1,-1]$。降阶后一般要用两行模态振型之差。直接把节点号当模态下标会改变接触运动。[有限元接口](fem.md)的矩阵投影只解决线性部分。

**峰值导数与稳定边界。** 在光滑正则点，$J=R_q$，令 $P$ 提取目标自由度的一对谐波系数。固定其余参数的局部峰值满足

$$
J q_\omega=-R_\omega,\qquad
\frac{d}{d\omega}\frac{\|Pq\|^2}{2}=(Pq)^T(Pq_\omega)=0.
$$

只满足驻值条件仍可能是极小值。还需检查曲率。折返点若 $J$ 奇异，需改用沿分支的参数化。稳定性考察周期扰动，Hill 指数 $\lambda$ 与单周期乘子 $\mu$ 满足 $\mu=e^{\lambda T}$。可参考[tmdsimpy 的射击法](https://github.com/tmd-lab/tmdsimpy/blob/28a3ec711fda5e244441848a33663d74d6e7ed66/tmdsimpy/postprocess/shooting.py#L77-L95)与[BifurcationKit 的单周期算子](https://github.com/bifurcationkit/BifurcationKit.jl/blob/6be2e6481836ddc7962d9f7aa625d507393d274f/src/periodicorbit/Floquet.jl#L59-L84)。摩擦内状态的周期映射仍需独立开发和验证。

## 检索范围与筛选

2026-12-13 通过 GitHub 仓库搜索查名称与简介。`harmonic balance` 取首页至多 100 条，其他查询各取首页至多 30 条。25 次查询共返回 353 条公开结果，按 `owner/repo` 去重后为 336 个名称，包含分叉仓库和同名无关项目。以下括号内是本次返回条数，零条只代表该查询未命中。

| 查询组 | 检索词与返回数 |
| --- | --- |
| 方向 | `harmonic balance` (100)、`nonlinear vibration` (30)、`谐波平衡` (30)、`非线性振动` (30)、`HBM AFT` (0) |
| `harmonic balance` 后分别追加 | `pytorch` (0)、`vibration` (6)、`friction` (0)、`sensitivity` (1)、`contact` (0)、`continuation` (2)、`automatic differentiation` (1)、`rotor` (1) |
| 相关方法 | `nonlinear vibration continuation` (0)、`nonlinear vibration contact` (0)、`nonlinear dynamics continuation Python` (0)、`friction dynamics vibration` (0)、`pseudo arclength continuation` (20)、`implicit differentiation torch` (2)、`implicit differentiation jax` (19) |
| 指定项目 | `tmdsimpy` (5)、`NLvib` (16)、`BifurcationKit.jl` (30)、`jaxopt` (30)、`torchopt` (30) |

按与机械振动、接触投影、延拓、微分或稳定性算法的关联选择候选，优先上游实现。用 GitHub 公共 API 查看 17 个候选的递归目录树，按固定提交抽读其中 15 库的 39 个源码文件和 1 份说明，最终列入 14 库。[ADPy](https://github.com/tiago-s-martins/ADPy/tree/9209b4ad10c35c4c1da0e503f20e90458774ddfc) 该提交只见说明，[gfb-two-frequency-hbm](https://github.com/NUGitHub4/gfb-two-frequency-hbm/tree/352ae70959ddccabc26d099ce9da757559528c67) 主要提供数据，[NLDV-project 抽查的脚本](https://github.com/NLDV-project/Harmonic-balance/blob/153f2889fc420fab733a7c013bb9eead944c152f/harmonic_balance.m#L1-L38)侧重单自由度线性示例。搜索顺序和仓库内容会变动，此处为定向抽样。
