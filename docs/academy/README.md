# NHP 研习室

[打开交互课程](index.html) · [代码地图](index.html#map) · [算例库](index.html#cases) · [研究作业](index.html#about) · [数值方法目录](../README.md)

下载完整仓库，使用现代浏览器打开同目录下的 index.html。课程使用原生 JavaScript 与随附的 KaTeX 0.16.28，支持离线阅读、公式排版、滑杆实验、CSV 导出、错题复习和 Markdown 笔记导出。网页不会自动运行 Python。阅读完整算例和源码需要保留仓库的相对路径。若网页托管环境只显示 HTML 源码，请在本地打开文件。可用斜杠键搜索课程、案例、类与函数。

## 学习路线

| 单元 | 要检验的问题 | 建议实验 |
|---|---|---|
| [A 谐波平衡](index.html#learn/a01) | 运动可重建是否保证接触力投影正确 | [混叠](index.html#lab/alias)与[窄脉冲](index.html#lab/gap) |
| [B 求根与延拓](index.html#learn/b01) | 同频解如何计数，怎样越过折点并判断稳定性 | [弧长参数](index.html#lab/fold)与[翻转](index.html#lab/floquet) |
| [C 非光滑力](index.html#learn/c01) | 两个切向如何共同消耗摩擦预算 | [圆盘投影](index.html#lab/circle)与[周期功](index.html#lab/friction) |
| [D 有限元](index.html#learn/d01) | 原方程的精度在消元和降阶后能否保持 | [PCG](index.html#lab/pcg)与[降阶](index.html#lab/modal) |
| [E 并行计算](index.html#learn/e01) | 装配、迭代、搬运与同步中谁主导总耗时 | [分块](index.html#lab/parallel)与[数据驻留](index.html#lab/memory) |
| [F 调用已有库](index.html#learn/f01) | 如何把小算例改造成有独立断言的计算实验 | [不平衡力](index.html#lab/load)与[伴随导数](index.html#lab/adjoint) |

阅读讲义时先写下变量的单位、输入的数组形状和预期变化。一次改一个参数，再检查方程残差、加阶或加密误差、解支和初始记忆。讲义为 125 个核心非初始化 Python 模块建立了算法索引。研究、论文和示范脚本另按入口讲解。233 个 Python 入口包括辅助程序，60 本 Notebook 中一部分使用同一脚本，入口数不等于独立物理实验数。

## 复现首页频响

[两自由度算例](../../demo/workflow.py)用单位质量、对角阻尼、耦合刚度、幅值 10 的正弦激励和单侧限位。令第一坐标为 $x_1$，反力为 $k\max(x_1-1,0)$。在 $4\le\omega\le8$ rad/s 上做 H3 事件积分与伪弧长延拓。仅改变限位刚度，弧长参数固定为 0.1。纵坐标为第一坐标的基频幅值 $\sqrt{a_1^2+b_1^2}$。

| 刚度 | 本次接受点数 | 离散峰所在角频率 (rad/s) | 离散峰幅 |
|---|---:|---:|---:|
| 2 | 134 | 6.33976 | 3.88328 |
| 4 | 133 | 6.39094 | 3.85057 |

首图读数使用接受点间的线性插值。要确认驻点应从邻近轨道出发解峰值方程，再加阶检查。离散峰频和峰幅的变化仅描述本算例。重新计算时先检查原残差，再对比图形，接受点数可能随浮点环境变化。其余实验在浏览器中以简化模型重算。性能实验输入是假定成本，硬件计时需用对应脚本独立复算。

## 检查与再生成

在仓库根目录安装项目依赖后运行下列命令。第一条按当前库重算首页教学曲线，刷新核心源码的符号索引，需要 NumPy、SciPy 和 PyTorch。第二条使用 Node.js 18 或更高版本，验证课程与案例映射、全部公式、源文件和行号、实验端点及数学反例，无需安装 npm 包。第三条刷新仓库原有的 Markdown 阅读版。

~~~bash
python -m docs.academy.build
node docs/academy/check.cjs
python -m docs.build_pages
~~~

六组讲义位于 a.js 至 f.js。cases.js 保存入口、标题与命令模板。intro.js、papers.js、research.js 使用源文件相对路径连接对应的研究目标、数值路线和验证条件。修改案例时同步维护这两侧，并复核所属试验的可用输入。补充交互模型时提供参数范围、坐标单位和独立检查，避免用有限参数网格宣称所有情形都已收敛。

本课程围绕合并点 5266a76 及后续 7de2c7c 求解代码编排。两处代码格式调整后按 59e7b35 更新符号索引。原始输入、计算日志和本机验收页面不随仓库发布。第三方公式渲染器和字体见 [KaTeX 许可](vendor/KaTeX-LICENSE.txt)。
