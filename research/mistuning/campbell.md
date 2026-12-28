# 汽轮机临界转速复算，固定模态频率会漏掉哪些交点

在 2500–3000 rpm 内，同样搜索前 6 阶模态和 EO1–6，固定采用 3000 rpm 的模态频率只能找到论文列出的 **3/5** 个交点。让频率随转速分段线性变化后得到 **5/5**，最大差约 **0.0532 rpm**。这一步验证的是对公开有限元频率表的处理。原始矩阵、振型与试验记录尚未取得。

## 实际机组和公开输入

A. M. Kokong、T. Widjayanto、H. Setiawan、A. R. Laksana 和 I. Djunaedi，[Natural Frequency Evaluation of Last Stage Steam Turbine Blade Power Plant Using Finite Element Method](https://doi.org/10.1088/1757-899X/1096/1/012092)，IOP Conference Series: Materials Science and Engineering 1096 (2021) 012092，[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)。本页从[官方 PDF](https://iopscience.iop.org/article/10.1088/1757-899X/1096/1/012092/pdf) 提取表 4–7，另算两种假设下的交点。

机组位于印尼 Tanjung Awar Awar 电厂，低压末级叶长 900 mm，额定转速 3000 rpm，叶片采用 17-4 PH，拉筋采用 15-5 PH。论文使用 ANSYS 2019 R2 分析单叶和五叶组。叶根与叶冠、拉筋连接采用简化约束。两套模型的差异还涉及边界条件，不能把全部差异解释为摩擦效应。

- 表 4、6 提供 0 至 3000 rpm、间隔 600 rpm 的 6 阶模态频率。计算直接读这两张表，保留 2400 rpm 样本用于区间左端插值。
- 表 5、7 提供 2500–3000 rpm 的临界转速。求交完成后才根据模态编号与激振阶次匹配。摘要独立读取，避免用摘要值覆盖表格。

## 本地复算

```bash
python -m pip install pypdf==6.10.0
python -m research.mistuning.campbell --download
python -m research.mistuning.campbell
python -m unittest discover -s tests -p test_campbell.py -v
```

默认缓存为本目录的 `results/campbell/kokong2021.pdf`。`--path` 可指定已有的官方文件，`--download` 仅在文件不存在时下载。IOP 封面包含下载信息，两次下载的 PDF 字节不同。脚本检查 DOI 和各表单位，空白归一后对表 4、5、6、7 的数值区与阶次后缀计算 SHA-256，校验通过再缓存。这个校验仅覆盖表格。若出版方更新数据，应先复核差异。当前版本 pypdf 可能提示原件存在重复的 `/Subtype` 字典项，本次两份文件的四表校验均通过。

```python
from research.mistuning.campbell import read, crossings
import numpy as np

single, group, abstract = read()
for case in (single, group):
    frozen = np.broadcast_to(case.hz[-1], case.hz.shape)
    print(crossings(case.rpm, frozen))
    print(crossings(case.rpm, case.hz, orders=range(1, 7), band=(2500, 3000)))
    print(case.reported)
```

## 单位和求交方式

转速 $N$ 的单位是 rpm。转频 $f_s=N/60$ 的单位是 Hz，角速度 $\Omega=2\pi f_s$ 的单位是 rad/s。对第 $m$ 阶模态与第 $k$ 阶激振，定义频差

$$
g_i=f_m(N_i)-k\frac{N_i}{60}.
$$

当相邻两点异号时，对频差作一次插值，求得

$$
N_* = N_i - g_i\,\frac{N_{i+1}-N_i}{g_{i+1}-g_i}.
$$

恰好落在数据点的零值只计一次。相同模态和阶次允许多个交点。若激振线与模态线在区间内整段重合，程序报告交点不孤立。搜索不向表格外推。对每个交点，用独立的 `numpy.interp` 计算模态频率，本例均满足 $|f_m(N_*)-kN_*/60|<10^{-10}$ Hz。

## 逐项对照

转速列单位均为 rpm。差值按插值结果减去表 5 或表 7 计算。列出五位小数便于复核插值，不能据此推断机组的测量精度。

| 模型 | 模态 | EO | 固定额定频率 | 随转速插值 | 论文表格 | 差值 |
|---|---:|---:|---:|---:|---:|---:|
| 单叶 | 1 | 1 | 区间外 | 2639.54684 | 2639.6 | −0.05316 |
| 单叶 | 2 | 2 | 2837.04 | 2915.21773 | 2915.2 | +0.01773 |
| 单叶 | 3 | 6 | 2724.30 | 2782.99882 | 2783.0 | −0.00118 |
| 五叶组 | 2 | 3 | 区间外 | 2548.42105 | 2548.4 | +0.02105 |
| 五叶组 | 3 | 5 | 2502.36 | 2563.09043 | 2563.1 | −0.00957 |

**五叶组的第一个交点存在原文冲突。** 摘要写 2648 rpm。表 7 与正文写 2548.4 rpm，表 6 独立插值得到 2548.42105 rpm。该交点的转频约为 42.47 Hz，三倍频激振约为 127.42 Hz。把转频直接当作模态频率会差三倍。

固定频率和插值两组都无需追加有限元求解。每组只检查 2 个模型、6 个模态、6 个激振阶次与 5 段相邻区间。使用额定工况的单个模态结果虽可减少前期有限元计算量，却会把两处交点推到搜索区间之外。若目标是确定危险转速，宜在候选交点附近增加实际转速采样，用振型跟踪确认模态归属。原表没有振型向量，按同一列跨转速跟踪是一项假设。采样点间还可能有相切、模态交换或短区间双交点。交点也无法直接预测共振幅值、稳定性和疲劳寿命。

## 其他汽轮机模型能验证什么

- [KTH / Durham 基准](https://doi.org/10.29008/etc2017-315) 的[公开后续论文](https://elib.dlr.de/126161/1/Schluess_2018_ISUAAAT.pdf) 表 1 与图 1 附近明确给出 60 静叶、65 动叶、920 mm 动叶展长、163.2 mm 平均半径处弦长、3000 rpm 和 4.2 mm 原始顶隙。该例面向气动弹性。参考文献 [16] 记录了 KTH 首弯归一化模态的历史入口，本次访问该页返回 404。另有[加叶冠的硕士论文记录](https://www.diva-portal.org/smash/record.jsf?pid=diva2:1196577)，本次访问返回 403。两者需分开核实。当前未获得结构矩阵和叶冠接触输入。
- [Enio Colonna 2026 年博士论文](https://iris.polito.it/bitstream/11583/3014646/2/Tesi_Colonna_Enio_s316326.pdf) 研究 Ansaldo Energia 汽轮机叶片摩擦接触。表 3 列出切向与法向刚度、摩擦系数、阻尼和外力等字段，并明确说明因保密约定不能公开参数值。可参照其计算流程，无法据此还原该工况。
- [Kaneko、Mori 与 Ohyama 的 3000 rpm、48 英寸整体叶冠试验](https://doi.org/10.1299/jsmeb.49.205) 提供另一条验证路径。图 11 为非接触转动试验，图 12 为叶冠变形，图 14 为模型机 Campbell 图，图 16 为共振应力对比。这里仅核实了论文内容，尚未从图中重建数据。
- 若要核对叶间响应分布，可接着阅读[末级叶冠 80 叶位实测](steam.md)。那是另一套试验，不能用其归一化幅值和本页有限元频率拼成同一台机器。
