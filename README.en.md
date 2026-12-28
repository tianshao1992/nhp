<p align="center"><img src="docs/figures/nhp-resonance.png" width="300" alt="nhp"></p>

# nhp · Nonlinear harmonic balance in PyTorch

[中文](README.md) · [Changelog](CHANGELOG.md) · [Four tutorials](demo/tutorials/README.md) · [14 worked examples](demo/basics/README.md) · [Shroud friction and CPU/GPU benchmarks](research/benchmarks/README.md) · [Documentation](docs/README.md) · [Numerical experiments](docs/methods/README.md) · [Paper comparisons](papers/README.md)

**A four-mass system has three periodic responses at both 70 and 80 Hz. Why does a sweep along the main branch find only one at 70 Hz?**

`nhp` follows periodic solutions through folds, tracks forced peaks and computes sensitivities and stability. Choose PyTorch autograd for a new force law or hand-derived derivatives for repeated solves. Both backends share the harmonic balance residual, event geometry and continuation solver.

## 01　A four-mass cubic spring and a detached resonance curve

![Detached roots at 70 Hz, a connected triple crossing at 80 Hz and extra folds with ten harmonics](docs/figures/cubic_isola.png)

In [Wang et al. (2022), Section 4.1](https://doi.org/10.1007/s12206-022-0108-8), **the other two responses at 70 Hz lie on the orange isola. At 80 Hz the main branch visits all three.** Even a finer continuation step along the main branch cannot reach the isola.

`CubicSearch` reduces one cubic spring to a scalar first-harmonic polynomial. Comparing its roots with corrected main-branch crossings gives a seed for the missing loop. Independent symbolic elimination counts four folds over all positive frequencies for this H = 1 model.

With ten harmonics the isola spans **63.6541–73.6937 Hz**. A separate multistart search recovers the same three responses at 70 Hz. Higher-order completeness remains open. [Numerical experiment](docs/methods/08_cubic_isola.ipynb) · [Demo notebook](demo/04_cubic_isola.ipynb) · [Source](demo/cubic_isola.py) · [Wang et al., Figs. 5–10 and Table 2](papers/2022_cubic_isola/README.md) · [Search methods](docs/cubic_isola.md)

## 02　Friction with lift-off and three forced peak loci

![Two coordinates, unilateral normal contact and a tangential Jenkins slider](docs/figures/contact_model.png)

The model follows [Petrov and Ewins (2003), Fig. 8](papers/2003_friction_interface/README.md). We balance the static preload at zero displacement. During stick, the slider position $z$ is fixed. During slip, $T=\pm\mu N$. Both physical forces vanish during separation.

$$
\begin{aligned}
\ddot x+0.4\dot x+40x+T &=100\sin\omega t,\qquad T=k_x(x-z),\\
\ddot y+0.4\dot y+80y+N-[N_0]_+ &=100\sin\omega t,\qquad N=[N_0+k_y y]_+ .
\end{aligned}
$$

![Frequency responses and forced first-harmonic maxima under four independent parameter sweeps](docs/figures/contact_peaks.png)

The dark lines connect **forced first-harmonic maxima** using the stationary criterion of [Petrov (2006)](https://doi.org/10.1115/GT2006-90147). The middle row shows a second tangential peak near the normal resonance. At baseline the normal peak occurs at 10.30709 rad/s. The local tangential peak follows at 10.46036 rad/s with 41.46% lift-off. Changing $k_x$ or $\mu$ leaves the normal response unchanged because coupling is one-way.

**The frequency interval stays at 5.3–12.4 rad/s.** The four parameter ranges are $k_x=2$–$160$, $k_y=5$–$180$, $N_0=-1200$ to $4000$ and $\mu=0.02$–$1$. Each column shows five representative frequency responses. Red dashes mark unstable peaks at negative preload and low friction.

**The preload column tracks both main peaks from full separation to full stick.** Squares on the dashed line mark an initial gap $g=30$, encoded by $N_0=-k_y g=-1200$. Triangles on the dotted line mark continuous contact without slip at $N_0=4000$. The orange curve at $N_0=1200$ matches the fully stuck normal response, yet the slider still slips near tangential resonance. The tangential peak reaches **13.66** at 1200 and **29.89** at 4000. [Preload bounds](docs/figures/preload_bounds.png)

![Peak frequency and amplitude over 102 preload levels, with a close look at unstable peaks and the transition to full stick](docs/figures/preload_peaks.png)

Both main peaks span all 102 levels. The high-frequency tangential peak appears at 61 sampled values from −947 to 845. Near a fold, `PeakSearch.solve_arc` corrects the peak using a local arc coordinate. The lower right panel shows five corners identified by one-sided slopes just before full stick.

At $k_y=180$, the forward sweep reaches the upper frequency limit on the low-amplitude branch. Continuing stiffness at 12.4 rad/s and sweeping back from the high-amplitude solution recovers the normal peak at 12.15897 and the tangential peak at 12.27273 rad/s. Across all four columns we identified **477 maxima in 171 independent cases**. At order ten, peak frequencies from analytic and automatic differentiation differed by at most $4.85\times10^{-12}$ rad/s.

[Notebook](demo/01_contact_peaks.ipynb) · [Model and tracking](demo/contact_peaks.py) · [Separate study of two lift-offs per cycle](docs/contact_wide.md)

## 03　Three masses, three stops and five responses at one frequency

![Spring chain with a different gap at each stop](docs/figures/stiff_stops_model.png)

Each stop contributes $f_{n,i}=k_s[x_i-g_i]_+$ with $k_s=10^{12}$ N/m. The five-harmonic branch turns four times between 40 and 130 rad/s. At 96 rad/s the same branch yields five corrected solutions.

![Five solutions and three contact pulses missed by a uniform phase grid](demo/results/reference/stiff_stops/figure.png)

On the orbit with the largest first-mass fundamental, 1,024 samples miss all three contacts. Event integration on the same waveform gives mean forces of **3.395, 2.324 and 0.597 N**. A second continuation path recovers the five solutions. Increasing the order from five to nine changes the largest first-mass fundamental by −5.1%. [Notebook](demo/02_stiff_stops.ipynb) · [Reproduce](demo/stiff_stops.py)

## 04　Sensitivity and stability of the same frictional contact

**Two stable vibrations at the same frequency.** At 10.3 rad/s, one solution stays in contact for the entire cycle. A second stable orbit separates for 43% of the cycle. Between them lies a third, unstable orbit. All three satisfy the same forced equations.

![Folded responses, normal and tangential growth rates and sensitivities to four contact parameters](docs/figures/contact_sensitivity.png)

Applying [Petrov's 2017 sensitivity approach](https://doi.org/10.1115/GT2017-64023) to the contact model in Example 02 requires propagating the slider's memory. We differentiate the switching times and the one-period map $\Phi$. The leading growth rate is $\sigma=\log\rho(\Phi)/P$ with period $P=2\pi/\omega$.

At 10.3 rad/s the three growth rates are **−0.20000, +0.09406 and −0.13645 s⁻¹**. Increasing $k_y$ locally decreases the middle branch's growth rate but increases the upper branch's rate. Across 72 derivative checks the largest absolute discrepancy against centered re-solves was $9.81\times10^{-9}$. Against [independent time-domain shooting](tests/test_contact_flow.py), the largest error in the twelve exponent real parts dropped from $1.55\times10^{-4}$ at order ten to $2.36\times10^{-6}$ s⁻¹ at order forty.

![Separated normal response, target growth contours and spacing between normal folds](docs/figures/contact_boundary.png)

Using the [2018 target-growth criterion](https://doi.org/10.1115/GT2018-76545), we follow two normal boundaries over 351 preload and stiffness pairs. At baseline the folds lie at **10.259342 and 10.395811 rad/s**. The unstable middle branch coexists with stable responses in this interval. This map covers positive real normal multipliers and a single separation window. Tangential boundaries, period doubling and complex crossings are outside the map.

[Notebook](demo/03_contact_stability.ipynb) · [Sensitivities](demo/contact_sensitivity.py) · [Boundary tracking](demo/contact_boundary.py) · [Methods and checks](docs/showcase.md)

## Choose a numerical task

One `HarmonicBalance` supplies the residual and its derivatives to four packages.

| Task | Python package | Entry points |
| --- | --- | --- |
| Correct one seed | [nhp.local](nhp/local/) | `NewtonSolver`, `LMSolver` |
| Discover additional roots | [nhp.discovery](nhp/discovery/) | `CubicSearch`, `multistart`, `deflate`, `homotopy` |
| Trace a branch | [nhp.continuation](nhp/continuation/) | `FrequencySweep`, `ParameterSweep`, `solve_loop`, `correct_fold` |
| Analyse a response | [nhp.analysis](nhp/analysis/) | `PeakTrack`, `PeakSearch`, `Sensitivity`, `Stability`, `contact_modes` |

The [Petrov research experiments](research/README.md) check high-stiffness initialization, independently find three contact orbits and measure peak-frequency errors after interface reduction. The [paper reproductions](papers/README.md) document the original cases separately.

## Run the examples

Use Python 3.11 or later. Scripts write local figures and tables under `demo/results/`. The 14 worked examples have editable source notebooks. Run `python -m demo.basics 05 06` to export two examples with plots.

The [paper catalog](papers/README.md) covers 30 Petrov entries and the Wang isola. All 30 Petrov entries have eight-blade FE analogues. The [mesh study](docs/disk_refinement.md) checks forced peaks and three coexisting responses using up to 128,160 active DOFs per cyclic sector (1,025,280 equivalent ring DOFs). Each `comparison.csv` maps individual figures to observables and documents differences in models and units. [Exploratory studies](research/README.md) can mature into demos or [numerical methods](docs/methods/README.md).

**Auditing a contact orbit.** [Three runnable labs](docs/contact_survey.md) examine a neglected seventh harmonic, a pair of intersections hidden inside one continuation step, and a contact missed by a time integrator. Each lab includes an independent check and a counterexample.

**Grazing contact at high order.** In [Lab 13](docs/methods/13_contact_krylov.ipynb) a converged H223 orbit misses a contact that lasts 0.000318 radians. Checking the stationary values of the trial normal force prompts refinement to H1055. The [method note](docs/contact_krylov.md) compares dense and matrix-free corrections and checks event timing against shooting.

**Moving folds and period doubling.** [Lab 14](docs/methods/14_turn_sensitivity.ipynb) differentiates the limiting stiffness with one bordered adjoint and checks three derivatives by re-solving neighboring folds. [Lab 15](docs/methods/15_contact_family.ipynb) finds three coexisting periodic responses, locates a multiplier crossing −1, and checks a two-period response in both time and frequency domains.

**Resolving weak subharmonics.** [Lab 16](docs/methods/16_contact_amplitude.ipynb) fixes the norm of the odd harmonics, solves for stiffness, then checks both predictors at the same stiffness. [The comparison](docs/contact_limits.md) shows how harmonic truncation shifts a fold and distorts a small alternating response even at tiny equilibrium residuals.

**Can an order check miss a weak response?** [Lab 17](docs/methods/17_contact_adaptive.ipynb) isolates alternating motion. [The study](docs/contact_adaptive.md) tests bounded restarts at a fold, the limits of neighboring orders and two linear solvers for an amplitude constraint. A separate two-leg shooting calculation checks the frequency-domain decisions.

**Does the mean response reveal local lift-off?** In the [eight-blade study](docs/shroud_patches.md), the mean joint stays closed while 96 of 256 nodal pairs open during the cycle. [Lab 18](docs/methods/18_shroud_stick.ipynb) shows how slip can also fall between time samples, even with accurate normal contact events.

**Are all the peaks real?** [Lab 19](docs/methods/19_sampling_phase.ipynb) compares three sampling grids with an analytic first-harmonic solution. The [distributed shroud study](docs/shroud_peaks.md) checks the resulting forced peaks and sensitivities against independent sparse field and adjoint solves.

**Can the response fall at the old resonance while the peak grows?** [Lab 20](docs/methods/20_pressure_peak.ipynb) shows the reversal with two friction patches. The [eight-blade study](docs/shroud_pressure.md) then tests how moving preload toward the outer edge changes the peak at fixed total load.

```bash
git clone https://github.com/tianshao1992/nhp.git
cd nhp
python -m pip install -e ".[demo,notebooks]"
python -m demo.cubic_isola --refine --no-show
python -m demo.contact_peaks --jobs 4 --no-show
python -m demo.stiff_stops --refine --no-show
python -m demo.contact_sensitivity --no-show
python -m demo.contact_boundary --no-show
```

For a quick comparison, solve the first tangential peak with both derivative backends. Both give approximately 6.991385 rad/s and 8.716122.

```python
from demo.contact_peaks import trace

for backend in ("analytic", "ad"):
    peak = next(trace("mu", "x_main", backend, values=[0.30]))
    print(backend, peak["omega_rad_s"], peak["A1x"])
```

## Separate integration error from derivative error

With $\theta=\omega t$, harmonic balance replaces the periodic orbit by a vector $q$ of real Fourier coefficients, including the mean. At a fixed frequency, Newton iterations solve

$$
R(q,\omega)=A(\omega)q+F_N(q)-F_L(\omega)=0.
$$

The nonlinear force projection $F_N$ can dominate the error. In the [stiff gap experiment](docs/methods/01_gap_integration.ipynb), the contact interval spans just $0.002809$ radians at $k=10^8$ and $\omega=7.0464254$ rad/s. All 1,024 equally spaced phase samples miss it. Automatic differentiation of that sampled force also misses the contact contribution.

**Choose the integration rule first.** For `Gap` and `Friction`, `integration="event"` locates changes in contact state and integrates the force over the resulting intervals. This follows the piecewise projection approach of [Petrov and Ewins (2003)](https://doi.org/10.1115/1.1539868). For a regular switching phase $G(\theta_*,q)=0$, its motion satisfies

$$
\frac{\partial\theta_*}{\partial q}=-\frac{G_q}{G_\theta}.
$$

**Then choose the derivative backend** in `HBConfig`.

- [`"analytic"`](nhp/forces/analytic/) assembles hand-derived tangents and directional derivatives. For a continuous gap spring the force vanishes at contact onset, cancelling a first-order boundary term. Differentiating the tangent still requires moving endpoints.
- [`"ad"`](nhp/forces/auto/) uses PyTorch autograd. It starts from a numerically located event and recovers its implicit derivative in the computation graph. [Experiment 07](docs/methods/07_event_derivatives.ipynb) traces the calculation. At grazing, $G_\theta$ can vanish and the regular formula breaks down.

### Measured cost of one fixed-frequency Newton solve

The [benchmark](demo/compare_derivatives.py) starts both solvers independently and compares nonlinear force Jacobians $J$ at the same converged coefficients. Times are medians of 11 runs with one PyTorch CPU thread after two warm-ups. The relative difference divides the Frobenius norm of the difference by the larger Jacobian norm.

| Model | Analytic (ms) | AD (ms) | Relative difference in $J$ |
|---|---:|---:|---:|
| Cubic spring | 6.31 | 17.45 | 4.65e−16 |
| Gap, $k=10$ | 12.35 | 38.10 | 6.98e−16 |
| Gap, $k=10^8$ | 23.13 | 64.70 | 6.65e−10 |
| Stick–slip | 23.11 | 84.48 | 1.06e−15 |
| Periodic separation | 29.19 | 88.38 | 6.98e−15 |
| Coupled friction | 25.82 | 154.51 | 4.00e−15 |
| Rotor rub | 220.91 | 78.33 | 1.97e−15 |

Newton iteration counts matched in every pair. The analytic path was faster for the five event-integrated cases. AD was faster for the sampled rotor rub with 4,096 phase points. Timings depend on hardware, discretization and the requested derivative order.

[Summary](demo/results/reference/derivatives/summary.csv) · [Individual measurements](demo/results/reference/derivatives/timings.csv) · [Comparison plot](demo/results/reference/derivatives/comparison.png)

## From a finite element mesh to a bladed disc

The [FE interface](docs/fem.md) reads ANSYS and Abaqus matrices or assembles the same T4 mesh with scikit-fem or Warp. The [18-sector benchmark](docs/rotor_fem.md) reduces 60,912 equations to 90 coordinates, including 36 physical interface displacements. At 140 Hz the linear port error falls from 4.61% to 3.16e-6 after inertial enrichment. The friction links are synthetic. [Engineering validation](docs/fem_plan.md) still requires shroud geometry and preload data.

Run `python -m demo.harmonic_methods` to compare [time collocation, aliasing and adaptive harmonic refinement](docs/harmonic.md) on a cubic oscillator and examine event integration for a unilateral stop.

## Petrov studies and related implementations

![Fundamental and second harmonic sweeps for five excitation amplitudes. The second harmonic has a corner at 3.4497 rad/s.](docs/figures/response_atlas.png)

These [computed responses](papers/2006_direct_resonance/README.md) use the oscillator from [Petrov (2006)](https://doi.org/10.1115/GT2006-90147), Fig. 4. Each color holds the excitation amplitude $a$ fixed. Both vertical scales are logarithmic. Dashed lines connect local maxima as $a$ varies. The break between $a=180$ and $181$ marks a step where additional solves could not establish a continuous peak trajectory.

At $a=400$ and $3.4497$ rad/s, a short interval of reverse slip appears near the orange diamond. [Experiment 06](docs/methods/06_nonsmooth_resonance.ipynb) locates the transition twice, first from the response slopes and then by solving for tangency to the friction limit.

```bash
python -m demo.compare_derivatives --repeat 11 --no-show
python -m papers.2006_direct_resonance.separation
python docs/figures/response_atlas.py
python -m unittest discover -s tests
```

The figure script combines the recomputed peak trajectories with the stored sweeps. The [2003 contact study](papers/2003_friction_interface/README.md) records phase and preload assumptions alongside 37 selected readings within their stated tolerances. The [paper catalog](papers/README.md) distinguishes partial reproductions, component checks and missing inputs. Industrial bladed-disc cases require additional matrices and interface data.

For smooth branches, try [implicit sensitivities](docs/methods/02_sensitivity.ipynb) and [Hill stability analysis](docs/methods/03_stability.ipynb). Hill analysis currently excludes friction elements with internal memory. For corners, [`PeakSearch`](nhp/analysis/peak_search.py) checks both sides of the peak and retries lost candidates with a local sweep. These checks are project extensions.

The [source comparison](docs/implementations.md) contrasts model assembly in NLvib, friction updates in tmdsimpy and residual differentiation in hb-ad. It covers implementation choices only. The linked tutorials and paper notes are primarily in Chinese.
