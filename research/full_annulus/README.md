# 完整叶盘模型和计算边界

**需要开放的全环质量、刚度矩阵时，先用 Academic Rotor。需要直接检查分体叶盘的几何接口时，选 TD-45。** FW05 则提供一套涡轮增压器整体叶轮网格，能独立检查扇区拼接。三者都缺少直接验证摩擦力所需的完整物理输入。当前三维非线性计算保留在 [TurboTopo 叶根研究](../blade_contact/study.md)。

| 公开来源 | 获得的整盘 | 本地核验 | 许可与限制 |
|---|---|---|---|
| [Academic Rotor](academic.md) · [Dryad](https://doi.org/10.5061/dryad.crjdfn360) · [Zenodo](https://doi.org/10.5281/zenodo.5985624) | 20° 扇区重建 18 叶整盘，60,912 个自由度 | 装配稀疏 $M,K$。节径 0 至 9 各求四阶模态，并检查全环与节径算子的行波响应 | 网格 CC0，Zenodo 包标注 MIT。连续叶盘，没有给出滑移界面 |
| [CalculiX FW05](fw05.md) · [官方示例](https://github.com/calculix/examples/tree/a079253398c05f96b019e8c07ce076e370ddeb75/cgx/turbine) | 30° 扇区重建 12 叶整体涡轮，121,669 节点 | 实际划分并拼接网格，检查 25,248 个 C3D20R 单元、周期面和体积 | 四个输入与 Ubuntu 软件包中标注 GPL-2 的文件一致。未运行模态和受迫响应 |
| [ANSYS TD-45 Rotor 67](td45.md) · [输入清单](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/ans_tec/tecmistuninginput.html) | 厂商直接提供 22 叶风扇整盘及扇区，260,348 节点 | 逐一核对整盘实体和接触面连接。189 个叶侧节点均找到盘面投影 | ANSYS 保留权利，未获开放再分发授权。原接头为绑定，见[静止失谐频响](../../docs/blade_mistuning.md) |

## 怎样推进到完整叶盘的非线性计算

1. **保留线性基准。** Academic Rotor 的节径分解可直接测试行波激振。若接触或失谐打破周期性，需保留全环耦合。几何拼接时的周期切面只用于位移连续和力传递。
2. **在真实接头做静平衡。** TD-45 具备双面网格，原绑定也在传递离心力。解除绑定前，需要确定实际榫槽、轴向限位、离心支撑和静态压力。几何投影得到的偏差不能直接指定为真实间隙。
3. **逐层核验。** 比较绑定和全粘模态，再比较各阶频响、界面功与分离时间。先在有物理接口的单扇区验证非线性和历史闭合，再进入调谐全环和非周期失谐。现有比较不能替代 Petrov 原文整盘的实验验证。

## 复算入口

各模型的来源和输入准备见上表。当前本地网格和压缩包均放在该主题的 `results/`。以下命令在仓库根目录使用已有文件运行。绘图使用 Matplotlib，原始输入与生成结果均由 Git 忽略。

```bash
python -m research.full_annulus.academic --order 2
python -m research.full_annulus.academic_plot
python -m research.full_annulus.fw05 --plot
python -m research.full_annulus.td45
python -m research.full_annulus.td45_plot
```

[Academic Rotor 振型图](academic_plot.py) 的变形最大值放大到转子半径的 6%，颜色显示归一化周向位移。FW05 的橙色只标识原始扇区。[TD-45 整盘与叶根图](td45_plot.py) 中的有符号偏差来自名义几何。
