# 按文献复算与跨版本对照

在同一输入、同一求解分支上，两个程序版本能否给出相同的振动响应？如果程序中断，能否保留此前的曲线并区分数值故障与物理失稳？本页介绍怎样从干净的源码快照重建逐篇技术文档，检查分支变化和计算失效。

## 证据的三个层次

| 层次 | 入口 | 能检查什么 | 不能推断什么 |
| --- | --- | --- | --- |
| 论文特定输入 | 各目录的 `run.py` | 按可核实的方程与参数重算指定图表，或在明确标识的小模型上检验方法 | 方法验证不补齐缺失的原模型输入，估读点不等于原始实验数据 |
| 统一八叶盘 | `python -m papers.fem --paper 2020_blade_root_joint` 等 | 在公开 H8 网格上比较接触、周期响应和稳定性算法，适合同工况跨版本比较 | 同一替代结构上的多个变化不构成多组独立物理验证 |
| 延伸研究 | `python -m papers.atlas_experiments` | 分离刚度、网格、谐波截断、相位采样、稳定性判据及求解路径的影响 | 一个入口完成不能证明其中每次试探都成功 |

[目录](../papers/catalog.csv)中的 31 条记录含 10 项可部分复算的原模型、7 项自设小模型的算法检验和 14 项尚缺原始结构或测量输入的研究。对应 17 个论文特定入口和 30 个独立八叶盘入口。一个目录可以同时有两种入口。另列 34 个独立研究模块，已被论文主程序调用的分解步骤不另计。后续新增的[恒预压分段解析对照](constant_preload.md)单独执行，未计入这 34 项。

## 重建离线图册

从仓库根目录运行。需要 Git、Python 3.11 或更高版本、项目依赖以及 `fem`、`demo` 选项和 `threadpoolctl`。先准备公开 NDCSI4-2018 的 `research/sector_mesh/results/simple_blade_disc.inp`。现有网格也可用 `--mesh` 显式传入，程序核对 [固定的 SHA-256](../papers/atlas_run.py)。复算过程无需论文 PDF 或原图。

以下为 PowerShell 示例。把候选版本和参照版本固定到提交号，输出目录选在仓库外并保持较短。每次计算都要指定新目录，以便保留旧结果。示例只在本地写入。

```powershell
$revision = git rev-parse HEAD
python -m papers.atlas_run --ref $revision --output ../paper-check/replay
python -m papers.atlas --run ../paper-check/replay --output ../paper-check
```

需要对照两个开发方向时，指定已核实的合并提交及两个父提交。例如以下命令会重新执行两个父版本的 30 个八叶盘入口。只有候选版采用本地修复后，才把旧合并版作为 `--previous` 传入，且必须有完整的执行回执。旧版中的失败仍可保留。

```powershell
$merge = git rev-parse 5266a76
$left = git rev-parse "$merge^1"
$right = git rev-parse "$merge^2"
python -m papers.atlas_run --ref $left --scope fem --output ../paper-check/left
python -m papers.atlas_run --ref $right --scope fem --output ../paper-check/right
python -m papers.atlas_run --ref $merge --output ../paper-check/before
python -m papers.atlas --output ../paper-check --run ../paper-check/replay --reference ../paper-check/left --reference ../paper-check/right --previous ../paper-check/before
```

仅检查延伸问题时，可用 `--only` 选择模块。省略该选项将执行整个扩展清单，包括高自由度的稀疏绕数实验。主批次与扩展批次须使用同一提交、网格和运行环境。生成页面时可将 `--experiments` 与 `--previous`、`--reference` 同时使用。

```powershell
python -m papers.atlas_experiments --ref $revision --output ../paper-check/studies --only jenkins_feedback normal_shooting
python -m papers.atlas --output ../paper-check --run ../paper-check/replay --experiments ../paper-check/studies
```

也可以把同一组扩展入口纳入父版本对照。下例接续前面的两个父版本、主批次与小规模扩展。每次需沿用完全相同的入口清单和次序。整套重算时，三次调用都省略 `--only`。

~~~powershell
python -m papers.atlas_experiments --ref $left --output ../paper-check/left-studies --only jenkins_feedback normal_shooting
python -m papers.atlas_experiments --ref $right --output ../paper-check/right-studies --only jenkins_feedback normal_shooting
python -m papers.atlas --output ../paper-check --run ../paper-check/replay --reference ../paper-check/left --reference ../paper-check/right --previous ../paper-check/before --experiments ../paper-check/studies --experiment-reference ../paper-check/left-studies --experiment-reference ../paper-check/right-studies
~~~

[扩展对照](../papers/atlas_study_compare.py)要求每个参照批次的提交同时出现在已核对的标准回归或历史回执中。`extensions/compare.html` 列出配对入口，原始表结构变化和任一程序中断均排除该项的数值汇总。对只有日志的入口，只配对本页声明的字段和行。存在未决等状态时，`extensions/study-warnings.csv` 给出提交、脚本、表、数据行号和判据，日志类行号依解析后的表计算。

打开 `../paper-check/index.html`。`pages/` 下有逐篇 HTML 和 Markdown，`extensions/` 存放扩展问题的图表和说明。保留输出目录的相对结构，本地页面链接到批次的计算图、数据、日志和输入。`coverage.csv` 记录入口状态与实际用时，`metrics.json` 记录指标的表名、列和运算。`comparisons.json`、`history.json` 分别保存并行开发版本和修复前后的对照。

## 本地 PDF 对照页的批次检查

逐篇计算和公开图册不需要 PDF。持有对应版本文档时，可另在本机用 Poppler 提页。页号按 PDF 文件中的位置从 1 计数。以 `comparison.csv` 的 `page` 列为准，先整理去重，再逐页调用 `pdftoppm`。核对页码、版本和图号之后再重建本地报告。

```bash
python -m papers.source_pages 2006_direct_resonance path/to/paper.pdf
python -m papers.fem --report --paper 2006_direct_resonance
python -m unittest tests.test_source_pages
```

旧处理每成功一页就更新一张 JPEG。若给错了文档版本，后面的某一页不存在，前几页已经换成新图。现在先将所需图片暂存于内存，检查页号、渲染退出码与 JPEG 起止标志，全部成功后才更新指定的本地文件。

| 校准输入 | 逐页写入 | 整组渲染后写入 |
|---|---:|---:|
| 18 页，30 张表共 156 处引用，按表去重 | 84 张正确 | 84 张正确 |
| 17 页，要求 14、15、17、18 | 失败，已更新 3 张 | 失败，更新 0 张 |

校准使用自行生成的页码标靶，每页绘制代表文件页号的五个深浅色块和第二行互补色块。逐张从渲染结果读取色块，与表中数字比较。此试验只验证选页、去重与失败处理，不校验论文内容或版本。保留失败前的旧文件也意味着它们可能过时，切勿把上次的结果混入当前报告。

额外内存约为一组 JPEG 的总大小。起止标志不能验证 JPEG 全部内容，写入阶段遇到磁盘故障时也不保证多文件同时回滚。原文页只保留在本机。见[提页实现](../papers/source_pages.py)与[无外部输入的回归测试](../tests/test_source_pages.py)。

## 可追溯的计算边界

1. [运行器](../papers/atlas_run.py)解析指定提交，只提取数值源码和输入清单，另复制经过摘要校验的 H8 网格。工作区的旧 `results` 不充当新结果。旧版 2019 年脚本自带三个工作进程，新版在图册中使用 `--workers 1`。
2. 每个入口启动新进程并写入独立日志。运行前检查 Torch 和已加载的数值库线程数，隐藏 CUDA 设备。这里的时间包括解释器启动、计算、写表和画图，不适合比较显卡或作软件加速承诺。
3. [复核器](../papers/atlas_audit.py)逐项检查提交号、实际参数、源码与网格摘要、日志、进程退出状态和产物清单。已退出但只留下部分曲线的任务记作失败。所有任务尝试完毕后写出 `status.json`，存在失败时运行器返回非零退出码。若批次中途停止而缺少完成回执，图册拒绝构建。
4. [读数模块](../papers/atlas_readout.py)按工况定位原表行。要求唯一的点遇到缺失或重复时会报错。有些解析导数只在部分行做差分复核，空白表示未采样。差分对照只纳入成对记录。2003 年摩擦界面案例的频率与幅值读图容差会分别重算。
5. 每张图与表给出量纲或原算例约定。固定频率的方程残差、周期回放、网格和谐波阶收敛、解支身份以及与参考曲线的一致程度是不同问题，应分别核查。

## 解释两个版本的差别

两张 CSV 的列名、顺序和行数相同，才按原行序比较。表结构变化需重新按工况分析。对数值单元定义

$$
e(a,b)=\frac{|a-b|}{1+\max(|a|,|b|)} .
$$

取 $10^{-7}$ 定位值得检查的条目。分母中的 1 沿用该列数值的单位，改用其他单位会改变此筛查量。判定物理可接受性仍须回到该工况的误差定义与未缩放差值。跨行排序发生变化时，应核对分支和参数，不能把排序差直接解释成精度损失。文本标签及空值变化另行列出。

例如，对比两版 [叶根分区算例](../papers/2020_blade_root_joint/fem.py) 时，在 2805 Hz、16 分区、H=1、64 个采样点的同一工况，一版 Anderson 迭代停滞后由 Newton 校正，另一版直接由 Anderson 完成。最终轴向位移约为 7.12888716 µm，两者相差约 $3.78\times10^{-11}$ µm。比较时应同时保留迭代路径、整场残差、端口位移相容性和能量误差。该例说明迭代路径可以变化而物理读数几乎不变。

修复前后回归另有一个层次。若某版 [2019 年碰摩算例](../papers/2019_high_energy_rubbing/README.md) 在 cos20 曲线上中断，修复后要分别检查原有共同曲线和原先缺失的点。前者检查是否发生大范围漂移，后者在单向全滑区有独立解析解。两类结果不得合并成原版的完整通过记录。

### 高刚度时，为什么整场残差合格仍会拒收？

[2003 年摩擦界面](../papers/2003_friction_interface/mixed.py)在同一位移下比较反力直接回放和混合更新。H7、128 个相位点、连续积分容差 $10^{-13}$ 的最高试算刚度为 $10^8$ N/µm。[复核程序](../papers/shroud.py)同时要求反力回代差小于 $10^{-7}$ N、整场残差界小于 $10^{-6}$ N 等条件。

| 计算版本 | 反力表示 | 反力回代差 (N) | 整场残差界 (N) | 判定 |
|---|---|---:|---:|---|
| 31b47f8 | 直接回放 | $2.262\times10^{-7}$ | $2.307\times10^{-7}$ | 反力超限 |
| 31b47f8 | 混合更新 | $1.026\times10^{-11}$ | $1.047\times10^{-11}$ | 通过 |
| 25980b7 | 直接回放 | $5.594\times10^{-8}$ | $5.704\times10^{-8}$ | 通过 |
| 25980b7 | 混合更新 | $4.709\times10^{-12}$ | $4.803\times10^{-12}$ | 通过 |

同一版本内，微小的位移舍入误差可能在回放时被高刚度放大。两次计算使用的代码版本不同，不能仅凭表中差别断定某一处代码造成改善。[混合反力说明](mixed_reaction.md)给出了更新公式和复算命令。

图册先定位最大试算刚度，再配对两条记录。先筛选通过项会丢失第一组的直接回放记录。若最高点只有未决标记，图册保留该状态。缺项和重复项都报错。只有两条均通过且分母大于零才列出残差界之比。

## 扩展实验怎样判读

图册中的“进程完成”只计进程退出和对应产物。单个入口内可能同时留下试探失败、回退、重复轨道或未决绕数，额外标记按原表数据行汇总，每一行至多计一次。未通过加密判据的中间记录也保留。带有失败的空值不得填成零。例如四周期谐波校正退回二周期重复根时，四分频振幅误差就失去了原有的比较对象。

- 多根问题先匹配工况，再按法向幅值排序逐根比较。使用相同 H、相位点数、空间细分和频率，避免把不同根的相位和耗散混在一起。匹配到的平衡根仍需独立检查稳定性。
- 双边 Hill 展开按有限谐波阶和轨道分列增长根计数。每格依次写偶、奇子空间计数。未决表示沿围道的误差界不足，不能以空白推断稳定。在临界附近，各阶按自己的临界预压选择试验点，表中并非固定同一压力的收敛检验。
- 若对称破缺追踪中断，单列失败回执。已写出的擦碰临界表可绘成部分图，保留频率、最小间隙斜率和对应的整场平衡。未写出的高阶表仍须从干净目录重算，不能借用其他提交的曲线。

当状态栏或标志栏标记 `false_stick` 时，将该行列入复核清单。两栏同时标记的行只计一次。

## 小规模自检

```bash
python -m unittest discover -s tests -p "test_paper_atlas*.py"
python -m unittest discover -s tests -p "test_paper_rubbing.py"
```

[数据与回执测试](../tests/test_paper_atlas.py)覆盖缺失和歧义工况、非有限值、读图容差、旧结果混入与失败状态错误。另有[研究图表测试](../tests/test_paper_atlas_studies.py)和[全滑复算测试](../tests/test_paper_rubbing.py)。测试通过只说明相应检查可执行。对实际问题仍要运行所需入口并查阅原始数值表。

原始数值输出、第三方网格、运行日志和本机报告均保留在本地。代码仓库只需维护数值实现、复算工具、方法说明和测试。
