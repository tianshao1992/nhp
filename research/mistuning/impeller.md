# 航空燃机的 13 扇区离心叶轮

[ANSYS 2025 R1，Technology Showcase 第 13 章](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/teclinearpertprobdesc.html) 提供带叶冠的离心叶轮，含 13 个主叶片和分流叶片。它适合做**独立划网的扇区与整环对照**，检查周期性、约束、预应力及激励。厂商模型采用叶冠与叶轮绑定，不包含叶冠摩擦滑移、实测失谐或运行试验。下文记录几何与厂商参照值。[独立模态与受迫响应](../../docs/impeller_response.md)另列修改网格后的数值对照和偏差。

## 复算与接口

[输入清单](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/teclinearpertinput.html) · [官方 ZIP](https://ansyshelp.ansys.com/public/Views/Secured/Doc_Assets/v251/MAPDL_showcase/td-13.zip) · [本地读取器](impeller.py)

ANSYS 保留版权。按来源条款下载，原始 ZIP、网格与命令流不随仓库分发。脚本固定 2025 R1 的 17,967,186 字节文件并检查 SHA-256，只读取数值块，不调用外部求解器或执行命令流。

```bash
python -m research.mistuning.impeller --download
python -m research.mistuning.impeller
python -m unittest discover -s tests -p test_impeller.py -v
```

默认缓存于 `results/impeller/td-13.zip`，也可用 `--file` 指向已有文件。没有缓存时，单元测试只执行合成网格、方向、参考值及错误输入检查。

```python
from research.mistuning import impeller as td

sector = td.read()
ring = td.read(full=True)
td.check(sector, ring)
print(sector.xyz[sector.probes])                # 叶冠观测点，mm
print(td.reference("free"))                     # 扇区各节径合并后的前十阶，Hz
print(td.reference("nonlinear", full=True))    # 预应力整环前十阶，Hz
print(td.uy_2920("free", full=True))            # 13 个全环测点，按文件顺序
```

节点索引全部从 0 开始，`xyz` 单位为 mm。`tetra` 按 SOLID187 顺序排列，先四个顶点，再依次为 12、23、31、14、24、34 边的中点。`shroud`、`impeller` 和 `pressure` 是两侧接触候选面和压力面，均为六节点三角形，先三个角点，再依次为 12、23、31 边的中点。

| 属性或统计量 | 扇区 | 独立整环 |
|---|---:|---:|
| 节点与未约束平移自由度 | 40,644 / 121,932 | 439,561 / 1,318,683 |
| `tetra` 二次四面体 | 23,239 | 257,891 |
| `material` 保留原编号 | 1 叶冠，2 叶轮 | 1–13 叶轮，14–26 叶冠 |
| `fixed` 三向固定节点 | 190 | 1,827 |
| `low` 与 `high` 周期对 | 2,223 | 无 |
| 叶冠 / 叶轮接触候选面 | 403 / 165 | 5,953 / 1,623 |
| `pressure_type` 原编号及面数 | 5 / 6 / 7，各 846 / 483 / 537 面 | 53 / 54 / 55，各 10,265 / 5,771 / 7,041 面 |
| 体积 mm³ | 24,450.131917 | 317,850.795401 |
| 质量 kg | 0.191934 | 2.495129 |

[材料与量纲](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/teclinearpertmatprop.html) 在两个部件上一致。CDB 数值按 N、mm、s、吨配平，$E=200000$ MPa，$\nu=0.3$，$\rho=7.85\times10^{-9}$ 吨/mm³，即 7850 kg/m³。热膨胀系数 $1.2\times10^{-5}$/°C。直接把 kg/mm³ 数值用于 N、mm、s 系统会把质量放大一千倍。

## 如何交叉检查

1. **旋转与固定端**。从 `CYCLIC_XREF_N` 提取互逆配对，不用最近节点替换。绕全局 $+Y$ 转 $\alpha=2\pi/13$，$\max_i \|R_y(\alpha)x_{L,i}-x_{H,i}\|=0.0084271$ mm。固定端位于轮毂，两侧各有 39 个已固定的周期节点。采用 $\exp(\mathrm i h\alpha)$ 的周向约定时，$u_H=\exp(\mathrm i h\alpha) R_y(\alpha)u_L$，固定节点先消元。全环 13 个观测点和扇区原节点 177 依次旋转 1 到 13 个节距后的坐标最大差为 $9.75\times10^{-9}$ mm。
2. **体积**。以重心坐标 $L_i$ 写二次形函数 $N_i=L_i(2L_i-1)$ 和 $N_{ij}=4L_iL_j$。几何映射 $x=\sum_i N_i x_i$ 的 Jacobian 行列式至多三次，采用五点三次精确积分。所有积分点的行列式均为正，这只覆盖所检查的采样点。两套网格的相对体积差 $13V_{s}/V_{360}-1=2.893\times10^{-6}$。只取四角点按直边四面体积分，两边分别得到 24,540.194433 和 319,014.077473 mm³，扇区体积会高估约 0.37%。
3. **接触与压力**。[原接触](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/teclinearpertmodel.html) 为 CONTA174 与 TARGE170 的双向纯罚绑定。接触单元的 `KEYOPT(2,9,12,10)` 分别为 1、1、5、1，实常数第三项 FKN=10 是系数。若重建绑定刚度，还需根据局部材料、网格与接触算法定义法向和切向刚度。读取器核对双向角色再保留每个物理面一次。两侧网格不匹配，须做面投影，不能按行配对。
4. **合力**。按每个 SURF154 外表面受均匀向内压力 $p=20$ MPa，三点积分 $F=-p\int (x_{,u}\times x_{,v})\,du\,dv$，扇区为 $(-3651.938,18828.513,-10740.751)$ N，整环为 $(0,244770.952,0)$ N，横向分量在舍入后为零。叶轮接触候选面中有 159/165 个同时标为压力面，整环为 1,584/1,623。两种属性分别保留。合力仅核对表面几何与载荷方向，无法单独验证求解器在接触遮挡时的载荷处理。

本地检查阈值取切面 0.01 mm、测点 $10^{-6}$ mm、相对体积差 $10^{-5}$。这些是针对该文件版本的回归条件。

## 厂商参考量及可比条件

[边界条件](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/teclinearpertbcload.html) · [分析步骤](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/teclinearpertanalysis.html) · [频率与幅值表](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/teclinearpertresults.html)

| `reference` 工况 | 模态分析静力基态 | 扇区 / 整环第一阶 Hz | 前十阶两模型最大相对差 |
|---|---|---:|---:|
| `free` | 轮毂固定，无预载 | 1710.10 / 1710.30 | 0.02835% |
| `linear` | 3000 rad/s，20 MPa，线性静力 | 1710.70 / 1710.90 | 0.03150% |
| `nonlinear` | 6000 rad/s，20 MPa，22→50°C，大变形静力 | 1707.30 / 1707.70 | 0.02736% |

表中相对差以整环为分母，根据厂商舍入后的频率计算。扇区的节径 0 至 6 合并排序后，2/3、5/6、7/8、9/10 阶为重根。第 13.7 节没有逐阶标注节径。整环独立网格出现微小分裂，不能直接解释为实物失谐。三种模型同时改变预载、转速和温度，频移也不能全部归因于大变形。

**预载模态与预载受迫响应的静力基态不同。** 后者仅施加 6000 rad/s 和 22→50°C，再在扰动阶段施加同相 20 MPa 谐波压力。无预载受迫分析只有谐波压力。两者都取 1% 阻尼比，在 1200 至 5500 Hz 分 20 个子步，观察叶冠外缘全局 $U_Y$。第 13.7 节给出 2920 Hz 处的幅值，按输入单位推定为 mm。无预载直接法为扇区 6.73、整环 6.56–6.58，预载直接法为扇区 11.15、整环 11.13–11.14。子步间隔 215 Hz，采样点不能用作连续峰值寻优的精确真值。

## 读取速度对照

整环 T10 表含 257,891 行、每行 21 个整数。解析器从固定格式和续行数计算整数个数。对同一块已解压字节串，比较 `np.fromstring(block, int, sep=" ")` 和显式传入 `count=257891*21`，每轮逐元素完全一致。Windows、Intel Core Ultra 9 290HX Plus、Python 3.11、NumPy 2.4.6，单进程，OpenMP 和 OpenBLAS 各限一线程。每种方法预热一次，交替三轮，使用 `perf_counter()` 记录解析和 reshape。

| 方法 | 中位耗时 | 三次范围 |
|---|---:|---:|
| 不提供个数 | 14.850 秒 | 13.127–14.950 秒 |
| 显式提供个数 | 0.451 秒 | 0.437–0.464 秒 |

本机该段解析加速约 33 倍。测试排除下载、解压、节点表、矩阵装配和特征求解，其他 NumPy 版本与内存分配器可能有不同表现。
