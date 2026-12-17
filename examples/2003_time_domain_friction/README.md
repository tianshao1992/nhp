# Petrov & Ewins · 时域摩擦与平面轨迹

[GT2003-38475](https://doi.org/10.1115/GT2003-38475) · [期刊](https://doi.org/10.1115/1.1644557) · [运行脚本](run.py) · [步长与力界核验](results/checks.csv)

## 刚性方程怎样积分

论文式 (4)–(6)、(12)–(18) 从微凸体弹性变形 $e=u-u_s$ 出发。本算例取各向同性切向刚度 $k(t)$，摩擦系数可随方向变化。

$$
f=k e,\quad L=\mu(t,\alpha)N(t),\qquad
\dot e=\dot u-\frac{1}{c}\tan\left(\frac{\pi\|f\|}{2L}\right)
\frac{f}{\|f\|}.
$$

在零力处滑移速度取零。用 $e$ 积分会自动包含 $\dot f$ 中的 $\dot k f/k$。求解过程见 [asperity_force](../../nhp/forces/transient.py)。每步先算 $p=k_i(e_{i-1}+\Delta u)$。标量刚度使末端力与 $p$ 同向，于是隐式 Euler 只需在 $s\in[0,1]$ 内解

$$
(\|p\|-Ls)\cos(\pi s/2)- (k_i\Delta t/c)\sin(\pi s/2)=0,\qquad
f_i=Ls\,p/\|p\|.
$$

这种写法避免靠近极限时直接求巨大正切值。法向力非正时清空变形历史。本文复算的轨迹保持正法载，分离瞬间的特殊初始条件未用于下图。时间从 0 至 $8\pi$，取零初始剪力，默认 $c=1000$。执行 `python -m examples.2003_time_domain_friction.run`。22 组时程各以每周期 1024、4096 步核对，逐分量最大差 0.227，所有力界比均小于 1。CSV 每周期存 512 点，积分与绘图保留细网格。这里核对参数和趋势，缺少原图数值表，未声称逐点吻合。

## 图 4–8　沿直线运动

图 4 采用图 5 的 $x=2\sin t,k_t=30,\mu=0.3,N=100$ 比较正则化。$c$ 从 10 提至 1000，最后一圈功从 143.88 降至 121.87。理想 Jenkins 极限为 $4L(2-L/k_t)=120$。图 5 改用 $N=100+a\sin t$，图 6 在 $a=80$ 时增加相位。图 7 取三阶位移 $2\sin t+\cos2t+0.8\sin2t+0.5\cos3t+\sin3t$ 和 $N=100+40\sin t+32\sin(2t+\pi/4)$。图 8 依次让摩擦系数、刚度、两者同时乘以 $(2+\exp(-0.1t))/3$。

![图 4](results/fig04.png)

![图 5](results/fig05.png)

![图 6](results/fig06.png)

![图 7](results/fig07.png)

![图 8](results/fig08.png)

## 图 9–13　平面运动

图 9–10 取 $x=2\sin t,y=a\cos t,k_t=100,\mu=0.3$。图 9 的正文和图注对长短轴比表述不一致，保留 $a=1,0.5,0.1$ 三组。箭头只表示方向和相对大小。图 11–12 按索引式 $x=b(\sin t+0.6\cos t),y=0.5b\cos t,N=100+40\cos t$，取 $b=10,1$。此式给出倾斜椭圆，和正文提到的小回环不完全相符，轨迹及 $t=3.43$ 的判断需要原排版核验。图 13 单独计算 81 个椭圆，横轴 $\rho_{\min}=a^2/2$，纵轴 $1-\min\|f\|/(\mu N)$，参考阈值 $\mu N/(2k_t)=0.15$ 是粘着可能出现的经验判断。

![图 9](results/fig09.png)

![图 10](results/fig10.png)

![图 11](results/fig11.png)

![图 12](results/fig12.png)

![图 13](results/fig13.png)

## 图 14　方向相关的摩擦系数

取 $b=10,k_t=30,N=100$，比较常数 0.3 与 $\mu=0.3[1-0.5\sin(\alpha-\phi)]$，其中 $\phi=0,\pi/2$。继承图 11 的轨迹解释。

![图 14](results/fig14.png)

图 15–17 的双叶片瞬态需补原始质量、阻尼、刚度和接触节点、激振时程。此算例不等同于周期 Jenkins 事件积分，不能把 $c$ 当作法向罚刚度。
