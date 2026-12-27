# 论文复算与逐图对照 / Papers

[按图号阅读](index.html) · [文献与 DOI 索引](catalog.csv) · [Petrov 理论导读](../docs/petrov.md) · [八叶盘模型与单位](../docs/disk_contact.md) · [返回项目](../README.md)

共 31 条文献记录，包括 30 条 Petrov 系列和 [Wang 等（2022）四自由度孤立环](2022_cubic_isola/README.md)。10 项部分复算原模型，7 项核验方法，14 项列出缺失输入。会议和期刊的重复内容只计一次证据。

**从一篇论文开始。** [2006 共振峰](2006_direct_resonance/README.md)的 `run.py` 复算论文小模型，`fem.py` 用独立八叶盘检验受迫峰轨迹。全部 30 篇 Petrov 文献都有独立有限元入口，`comparison.csv` 逐项列出原图号、本例子图、观测量、趋势和差别。即使替代模型完成，原模型缺少输入时仍标为「待输入」。图号与页码采用本地文献版本。2018 年微滑、2019 年静力统计及高能碰摩、2022 年 ContaDyn 的定位依据全文缓存，未逐页目视核对。

~~~bash
python -m pip install -e ".[fem,demo,notebooks]"
python -m papers.2022_cubic_isola.run
python -m papers.2006_direct_resonance.run
python -m papers.fem --download --paper 2006_direct_resonance
~~~

在仓库根目录运行。最后一条校验并缓存公开网格，只算选定论文的有限元替代算例。打开该篇 `results/fem/index.html` 查看本机图表。把命令中的 `--paper 2006_direct_resonance` 去掉即独立运行全部 30 篇，另生成汇总页 `papers/results/index.html`。原模型数据在各篇 `results/`。新生成的计算结果和原文页均保留在本机。

**并排查看原图。** 如持有对应版本的 PDF，可安装 Poppler，运行 `python -m papers.source_pages 2006_direct_resonance path/to/paper.pdf`，再执行 `python -m papers.fem --report --paper 2006_direct_resonance`。页码从 PDF 文件第一页起计。比较前请核对版本，页序不同时以图号为准。没有 PDF 时仍可阅读图号、趋势与计算图。

`python -m papers.build` 刷新公开索引和网页，不运行数值求解。加 `--books` 可由已有原模型数据重建 Petrov 计算笔记。Wang 算例的 Notebook 手写并直接执行求解。`python -m docs.build_pages` 生成与 Markdown 相邻的 HTML。

| 论文与说明 | 原模型范围 | 图号或所需输入 | 计算与对照 |
|---|---|---|---|
| [2001 最坏失谐](2001_worst_mistuning/README.md) | 待输入 | 逐叶模态与约束、制造偏差边界、频带和激励阶次 | [叶冠](2001_worst_mistuning/fem.py) · [逐图对照](2001_worst_mistuning/comparison.csv) |
| [2003 接触、粘滑与分离](2003_friction_interface/README.md) | 复算 | 图2–8，44条轨迹及预载、相位对照 | [原算例](2003_friction_interface/run.py) · [Notebook](2003_friction_interface/notebook.ipynb) · [数据](2003_friction_interface/results/) · [叶冠](2003_friction_interface/fem.py) · [逐图对照](2003_friction_interface/comparison.csv) |
| [2003 时域摩擦与微凸体](2003_time_domain_friction/README.md) | 复算 | 图4–14，22组时程及曲率扫描，轨迹有歧义 | [原算例](2003_time_domain_friction/run.py) · [Notebook](2003_time_domain_friction/notebook.ipynb) · [数据](2003_time_domain_friction/results/) · [叶冠](2003_time_domain_friction/fem.py) · [逐图对照](2003_time_domain_friction/comparison.csv) |
| [2004 直接参数延拓](2004_direct_parameters/README.md) | 方法 | 固定频率的参数路径，工业模型待补 | [原算例](2004_direct_parameters/run.py) · [Notebook](2004_direct_parameters/notebook.ipynb) · [数据](2004_direct_parameters/results/) · [叶冠](2004_direct_parameters/fem.py) · [逐图对照](2004_direct_parameters/comparison.csv) |
| [2004 失谐与接触离散性](2004_mistuned_contacts/README.md) | 待输入 | 扇区矩阵、接触映射、逐片间隙序列与失谐样本 | [叶冠](2004_mistuned_contacts/fem.py) · [逐图对照](2004_mistuned_contacts/comparison.csv) |
| [2005 受迫响应灵敏度](2005_response_sensitivity/README.md) | 复算 | 图1–2，恒载、变载与局部导数 | [原算例](2005_response_sensitivity/run.py) · [Notebook](2005_response_sensitivity/notebook.ipynb) · [数据](2005_response_sensitivity/results/) · [叶冠](2005_response_sensitivity/fem.py) · [逐图对照](2005_response_sensitivity/comparison.csv) |
| [2006 直接求共振](2006_direct_resonance/README.md) | 复算 | 图1–7，摩擦、间隙与立方峰值 | [原算例](2006_direct_resonance/run.py) · [Notebook](2006_direct_resonance/notebook.ipynb) · [数据](2006_direct_resonance/results/) · [叶冠](2006_direct_resonance/fem.py) · [逐图对照](2006_direct_resonance/comparison.csv) |
| [2007 随机响应](2007_stochastic_response/README.md) | 方法 | 局部概率近似与重求解，叶盘样本待补 | [原算例](2007_stochastic_response/run.py) · [Notebook](2007_stochastic_response/notebook.ipynb) · [数据](2007_stochastic_response/results/) · [叶冠](2007_stochastic_response/fem.py) · [逐图对照](2007_stochastic_response/comparison.csv) |
| [2008 峰值灵敏度·会议稿](2008_peak_sensitivity/README.md) | 方法 | 增广峰值问题，工业模型待补 | [原算例](2008_peak_sensitivity/run.py) · [Notebook](2008_peak_sensitivity/notebook.ipynb) · [数据](2008_peak_sensitivity/results/) · [叶冠](2008_peak_sensitivity/fem.py) · [逐图对照](2008_peak_sensitivity/comparison.csv) |
| [2009 气动耦合失谐响应](2009_aeroelastic_forcing/README.md) | 待输入 | 频变气动阻抗、复模态、失谐向量和行波载荷 | [叶冠](2009_aeroelastic_forcing/fem.py) · [逐图对照](2009_aeroelastic_forcing/comparison.csv) |
| [2009 峰值灵敏度·期刊版](2009_peak_sensitivity/README.md) | 方法 | 与会议稿有关联，不能视为独立实验 | [原算例](2009_peak_sensitivity/run.py) · [Notebook](2009_peak_sensitivity/notebook.ipynb) · [数据](2009_peak_sensitivity/results/) · [叶冠](2009_peak_sensitivity/fem.py) · [逐图对照](2009_peak_sensitivity/comparison.csv) |
| [2009 响应稳健性](2009_response_robustness/README.md) | 方法 | 结构与载荷导数，悬臂与盘模型待补 | [原算例](2009_response_robustness/run.py) · [Notebook](2009_response_robustness/notebook.ipynb) · [数据](2009_response_robustness/results/) · [叶冠](2009_response_robustness/fem.py) · [逐图对照](2009_response_robustness/comparison.csv) |
| [2009 旋转台架与气动试验](2009_rotating_rig/README.md) | 待输入 | 转速同步时序、应变计映射、数值流场、结构模型和校准值 | [叶冠](2009_rotating_rig/fem.py) · [逐图对照](2009_rotating_rig/comparison.csv) |
| [2010 高精度降阶](2010_reduced_frf/README.md) | 方法 | 多自由度参考柔度修正 | [原算例](2010_reduced_frf/run.py) · [Notebook](2010_reduced_frf/notebook.ipynb) · [数据](2010_reduced_frf/results/) · [叶冠](2010_reduced_frf/fem.py) · [逐图对照](2010_reduced_frf/comparison.csv) |
| [2011 颤振极限环耗能](2011_flutter_energy/README.md) | 方法 | 图9宏观滑移耗能，缺气动供能和模型 | [原算例](2011_flutter_energy/run.py) · [Notebook](2011_flutter_energy/notebook.ipynb) · [数据](2011_flutter_energy/results/) · [叶冠](2011_flutter_energy/fem.py) · [逐图对照](2011_flutter_energy/comparison.csv) |
| [2011 多参数峰值寻优](2011_multiparametric_peaks/README.md) | 待输入 | 三种 FE 模型、接触位置与载荷、参数范围和约束 | [叶冠](2011_multiparametric_peaks/fem.py) · [逐图对照](2011_multiparametric_peaks/comparison.csv) |
| [2012 摩擦参数实测与估计](2012_friction_measurement/README.md) | 待输入 | 法载及力位移同步时序、温度、表面状态、装置校准与试验台矩阵 | [叶冠](2012_friction_measurement/fem.py) · [逐图对照](2012_friction_measurement/comparison.csv) |
| [2014 极限环灵敏度](2014_flutter_sensitivity/README.md) | 待输入 | 气动负阻尼、模态归一化、接触参数和原始结构矩阵 | [叶冠](2014_flutter_sensitivity/fem.py) · [逐图对照](2014_flutter_sensitivity/comparison.csv) |
| [2015 对称性破缺](2015_symmetry_breaking/README.md) | 复算 | 图3–8，分岔与切支 | [原算例](2015_symmetry_breaking/run.py) · [Notebook](2015_symmetry_breaking/notebook.ipynb) · [数据](2015_symmetry_breaking/results/) · [叶冠](2015_symmetry_breaking/fem.py) · [逐图对照](2015_symmetry_breaking/comparison.csv) |
| [2016 周期解稳定性](2016_periodic_stability/README.md) | 复算 | 图1–12，会议与期刊共用一个记录 | [原算例](2016_periodic_stability/run.py) · [Notebook](2016_periodic_stability/notebook.ipynb) · [数据](2016_periodic_stability/results/) · [叶冠](2016_periodic_stability/fem.py) · [逐图对照](2016_periodic_stability/comparison.csv) |
| [2017 失谐叶盘受迫响应导数](2017_mistuning_sensitivity/README.md) | 待输入 | 节点质量映射、叶片频率扰动模型、模态矩阵和外载 | [叶冠](2017_mistuning_sensitivity/fem.py) · [逐图对照](2017_mistuning_sensitivity/comparison.csv) |
| [2017 稳定性灵敏度](2017_stability_sensitivity/README.md) | 复算 | 图1–13，指数分支与参数导数 | [原算例](2017_stability_sensitivity/run.py) · [Notebook](2017_stability_sensitivity/notebook.ipynb) · [数据](2017_stability_sensitivity/results/) · [叶冠](2017_stability_sensitivity/fem.py) · [逐图对照](2017_stability_sensitivity/comparison.csv) |
| [2018 失稳边界](2018_instability_boundary/README.md) | 复算 | 图2–8，立方与间隙边界 | [原算例](2018_instability_boundary/run.py) · [Notebook](2018_instability_boundary/notebook.ipynb) · [数据](2018_instability_boundary/results/) · [叶冠](2018_instability_boundary/fem.py) · [逐图对照](2018_instability_boundary/comparison.csv) |
| [2018 叶根微滑模态阻尼](2018_microslip_damping/README.md) | 待输入 | 叶根压力、接触面积、微滑材性、振型及能量归一化 | [叶冠](2018_microslip_damping/fem.py) · [逐图对照](2018_microslip_damping/comparison.csv) |
| [2019 单晶取向与模态导数](2019_anisotropic_modes/README.md) | 待输入 | 晶体弹性张量、取向旋转约定、网格和材料导数矩阵 | [叶冠](2019_anisotropic_modes/fem.py) · [逐图对照](2019_anisotropic_modes/comparison.csv) |
| [2019 各向异性受迫响应](2019_anisotropic_response/README.md) | 待输入 | 晶体取向样本、叶片模型、接触节点、激振和模态数据 | [叶冠](2019_anisotropic_response/fem.py) · [逐图对照](2019_anisotropic_response/comparison.csv) |
| [2019 高能碰摩](2019_high_energy_rubbing/README.md) | 复算 | 图6–11，印刷参数与诊断假设分列 | [原算例](2019_high_energy_rubbing/run.py) · [Notebook](2019_high_energy_rubbing/notebook.ipynb) · [数据](2019_high_energy_rubbing/results/) · [叶冠](2019_high_energy_rubbing/fem.py) · [逐图对照](2019_high_energy_rubbing/comparison.csv) |
| [2019 静力响应不确定性](2019_static_uncertainty/README.md) | 待输入 | 叶根几何、样本和压力边界、静力位移、训练验证划分 | [叶冠](2019_static_uncertainty/fem.py) · [逐图对照](2019_static_uncertainty/comparison.csv) |
| [2020 叶根接头建模](2020_blade_root_joint/README.md) | 待输入 | 面片面积、预压分布、节点对应、约束、模态和失谐数据 | [叶冠](2020_blade_root_joint/fem.py) · [逐图对照](2020_blade_root_joint/comparison.csv) |
| [2022 ContaDyn 台架验证](2022_contadyn_validation/README.md) | 待输入 | 试验转速、叶片编号和幅值、激振标定、调谐及失谐矩阵、接触几何 | [叶冠](2022_contadyn_validation/fem.py) · [逐图对照](2022_contadyn_validation/comparison.csv) |
| [2022 Wang 等 · 四自由度立方弹簧的孤立环](2022_cubic_isola/README.md) | 复算 | 第 4.1 节图 5–10、表 1 参数与表 2 解数 | [原算例](2022_cubic_isola/run.py) · [Notebook](2022_cubic_isola/notebook.ipynb) |
