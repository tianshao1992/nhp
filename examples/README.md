# Petrov 论文复算

[离线阅读全部结果](index.html) · [文献与 DOI 索引](catalog.csv) · [理论导读](../docs/petrov.md) · [返回项目](../README.md)

**[八叶盘叶冠摩擦专题](shroud/README.md)** · [Notebook](shroud/notebook.ipynb)　20 篇论文共用一个独立有限元模型，按接触、共振、稳定性、失谐和分布接触逐项对照。专题只作定性比较，原模型的复算范围保持不变。

收录 30 条文献记录，其中 9 项部分复算原模型、7 项核验方法、14 项列出待补输入。会议和期刊的重复内容不作为独立证据。**复算**表示原模型至少有一项可计算，范围见每篇说明。**方法**使用独立小模型或只核验一个物理分量。**待输入**列出原文算例、核验关系及缺失的原始数据。

在仓库根目录执行 `python -m examples.2003_friction_interface.run --jobs 4`，其他论文将目录名代入 `python -m examples.<目录名>.run`。重新计算会更新本篇的 `results/`，与 `demo/results/` 分开。Notebook 默认查看已算数据，将 `recompute` 设为 `True` 可完整复算。个别分支耗时较长，建议限制 BLAS 和 OpenMP 线程数。

网页与 Notebook 共用各目录的 README。需要刷新时安装 Pandoc 和 `pip install -e ".[demo,notebooks]"`，执行 `python -m examples.build`，该命令只读取已有数值结果。

| 论文与说明 | 范围 | 图号或所需输入 | 入口 |
|---|---|---|---|
| [2001 最坏失谐](2001_worst_mistuning/README.md) | 待输入 | 逐叶模态与约束、制造偏差边界、频带和激励阶次 | — |
| [2003 接触、粘滑与分离](2003_friction_interface/README.md) | 复算 | 图2–8，44条轨迹及预载、相位对照 | [脚本](2003_friction_interface/run.py) · [Notebook](2003_friction_interface/notebook.ipynb) · [数据](2003_friction_interface/results/) |
| [2003 时域摩擦与微凸体](2003_time_domain_friction/README.md) | 复算 | 图4–14，22组时程及曲率扫描，轨迹有歧义 | [脚本](2003_time_domain_friction/run.py) · [Notebook](2003_time_domain_friction/notebook.ipynb) · [数据](2003_time_domain_friction/results/) |
| [2004 直接参数延拓](2004_direct_parameters/README.md) | 方法 | 固定频率的参数路径，工业模型待补 | [脚本](2004_direct_parameters/run.py) · [Notebook](2004_direct_parameters/notebook.ipynb) · [数据](2004_direct_parameters/results/) |
| [2004 失谐与接触离散性](2004_mistuned_contacts/README.md) | 待输入 | 扇区矩阵、接触映射、逐片间隙序列与失谐样本 | — |
| [2005 受迫响应灵敏度](2005_response_sensitivity/README.md) | 复算 | 图1–2，恒载、变载与局部导数 | [脚本](2005_response_sensitivity/run.py) · [Notebook](2005_response_sensitivity/notebook.ipynb) · [数据](2005_response_sensitivity/results/) |
| [2006 直接求共振](2006_direct_resonance/README.md) | 复算 | 图1–7，摩擦、间隙与立方峰值 | [脚本](2006_direct_resonance/run.py) · [Notebook](2006_direct_resonance/notebook.ipynb) · [数据](2006_direct_resonance/results/) |
| [2007 随机响应](2007_stochastic_response/README.md) | 方法 | 局部概率近似与重求解，叶盘样本待补 | [脚本](2007_stochastic_response/run.py) · [Notebook](2007_stochastic_response/notebook.ipynb) · [数据](2007_stochastic_response/results/) |
| [2008 峰值灵敏度·会议稿](2008_peak_sensitivity/README.md) | 方法 | 增广峰值问题，工业模型待补 | [脚本](2008_peak_sensitivity/run.py) · [Notebook](2008_peak_sensitivity/notebook.ipynb) · [数据](2008_peak_sensitivity/results/) |
| [2009 气动耦合失谐响应](2009_aeroelastic_forcing/README.md) | 待输入 | 频变气动阻抗、复模态、失谐向量和行波载荷 | — |
| [2009 峰值灵敏度·期刊版](2009_peak_sensitivity/README.md) | 方法 | 与会议稿有关联，不能视为独立实验 | [脚本](2009_peak_sensitivity/run.py) · [Notebook](2009_peak_sensitivity/notebook.ipynb) · [数据](2009_peak_sensitivity/results/) |
| [2009 响应稳健性](2009_response_robustness/README.md) | 方法 | 结构与载荷导数，悬臂与盘模型待补 | [脚本](2009_response_robustness/run.py) · [Notebook](2009_response_robustness/notebook.ipynb) · [数据](2009_response_robustness/results/) |
| [2009 旋转台架与气动试验](2009_rotating_rig/README.md) | 待输入 | 转速同步时序、应变计映射、数值流场、结构模型和校准值 | — |
| [2010 高精度降阶](2010_reduced_frf/README.md) | 方法 | 多自由度参考柔度修正 | [脚本](2010_reduced_frf/run.py) · [Notebook](2010_reduced_frf/notebook.ipynb) · [数据](2010_reduced_frf/results/) |
| [2011 颤振极限环耗能](2011_flutter_energy/README.md) | 方法 | 图9宏观滑移耗能，缺气动供能和模型 | [脚本](2011_flutter_energy/run.py) · [Notebook](2011_flutter_energy/notebook.ipynb) · [数据](2011_flutter_energy/results/) |
| [2011 多参数峰值寻优](2011_multiparametric_peaks/README.md) | 待输入 | 三种 FE 模型、接触位置与载荷、参数范围和约束 | — |
| [2012 摩擦参数实测与估计](2012_friction_measurement/README.md) | 待输入 | 法载及力位移同步时序、温度、表面状态、装置校准与试验台矩阵 | — |
| [2014 极限环灵敏度](2014_flutter_sensitivity/README.md) | 待输入 | 气动负阻尼、模态归一化、接触参数和原始结构矩阵 | — |
| [2015 对称性破缺](2015_symmetry_breaking/README.md) | 复算 | 图3–8，分岔与切支 | [脚本](2015_symmetry_breaking/run.py) · [Notebook](2015_symmetry_breaking/notebook.ipynb) · [数据](2015_symmetry_breaking/results/) |
| [2016 周期解稳定性](2016_periodic_stability/README.md) | 复算 | 图1–12，会议与期刊共用一个记录 | [脚本](2016_periodic_stability/run.py) · [Notebook](2016_periodic_stability/notebook.ipynb) · [数据](2016_periodic_stability/results/) |
| [2017 失谐叶盘受迫响应导数](2017_mistuning_sensitivity/README.md) | 待输入 | 节点质量映射、叶片频率扰动模型、模态矩阵和外载 | — |
| [2017 稳定性灵敏度](2017_stability_sensitivity/README.md) | 复算 | 图1–13，指数分支与参数导数 | [脚本](2017_stability_sensitivity/run.py) · [Notebook](2017_stability_sensitivity/notebook.ipynb) · [数据](2017_stability_sensitivity/results/) |
| [2018 失稳边界](2018_instability_boundary/README.md) | 复算 | 图2–8，立方与间隙边界 | [脚本](2018_instability_boundary/run.py) · [Notebook](2018_instability_boundary/notebook.ipynb) · [数据](2018_instability_boundary/results/) |
| [2018 叶根微滑模态阻尼](2018_microslip_damping/README.md) | 待输入 | 叶根压力、接触面积、微滑材性、振型及能量归一化 | — |
| [2019 单晶取向与模态导数](2019_anisotropic_modes/README.md) | 待输入 | 晶体弹性张量、取向旋转约定、网格和材料导数矩阵 | — |
| [2019 各向异性受迫响应](2019_anisotropic_response/README.md) | 待输入 | 晶体取向样本、叶片模型、接触节点、激振和模态数据 | — |
| [2019 高能碰摩](2019_high_energy_rubbing/README.md) | 复算 | 图6–11，印刷参数与诊断假设分列 | [脚本](2019_high_energy_rubbing/run.py) · [Notebook](2019_high_energy_rubbing/notebook.ipynb) · [数据](2019_high_energy_rubbing/results/) |
| [2019 静力响应不确定性](2019_static_uncertainty/README.md) | 待输入 | 叶根几何、样本和压力边界、静力位移、训练验证划分 | — |
| [2020 叶根接头建模](2020_blade_root_joint/README.md) | 待输入 | 面片面积、预压分布、节点对应、约束、模态和失谐数据 | — |
| [2022 ContaDyn 台架验证](2022_contadyn_validation/README.md) | 待输入 | 试验转速、叶片编号和幅值、激振标定、调谐及失谐矩阵、接触几何 | — |
