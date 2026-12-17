<p align="center"><img src="docs/figures/nhp-resonance.png" width="300" alt="nhp"></p>

# nhp · Nonlinear harmonic balance in PyTorch

[中文](README.md) · [Documentation](docs/README.md) · [Numerical experiments](docs/notebooks/README.md) · [Petrov studies](examples/README.md)

**A lower resonance peak can be unstable.** `nhp` follows forced responses through folds, tracks their peaks and computes sensitivities and stability. Define the mass, damping and stiffness matrices, the load and the nonlinear force. Switch between hand-derived tangents and PyTorch autograd without changing the model or the continuation solver.

## 01　Rotor rub and peak stability

![Forced responses and peak loci under changes in unbalance and friction](demo/results/reference/rub_peaks/figure.png)

At $U=80$ g·mm, increasing friction from 0.20 to 0.70 reduces the peak radius from **158.85 to 121.02 μm**. The orbit at the peak loses stability near $\mu=0.375095$. Filled circles mark stable peaks and open circles mark unstable peaks. The dashed paths connect forced maxima as a parameter varies.

Both backends computed 1,457 points along nine distinct sweeps and 123 peak records. The synchronous circular solution checks the peak locations. A rotating-frame variational equation checks the Hill growth rates. [Model and solver](demo/rub_peaks.py) · [Peak records](demo/results/reference/rub_peaks/peaks.csv)

## 02　Three masses, three stops and five responses at one frequency

![Five solutions at 96 rad/s and three contact pulses missed by the phase grid](demo/results/reference/stiff_stops/figure.png)

At a stop stiffness of $10^{12}$ N/m, the five-harmonic branch turns four times between 40 and 130 rad/s. At 96 rad/s, five corrected solutions lie on this branch. For the solution with the largest first-mass fundamental amplitude, all three contacts fall **between** uniform samples. On the same waveform, 1,024 samples return zero mean force at all three stops. Event integration gives **3.395, 2.324 and 0.597 N**.

An independent continuation path reaches these solutions by increasing stiffness. Increasing the order from five to nine reduces the largest first-mass fundamental amplitude at this section by 5.1%. [Reproduce](demo/stiff_stops.py) · [Frequency responses](demo/results/reference/stiff_stops/sweeps.csv) · [Projection and derivative checks](demo/results/reference/stiff_stops/checks.csv)

## 03　Sensitivity and stability through folds

![Three forced-response branches, stiffness sensitivities and two fold loci](demo/results/reference/branch_stability/figure.png)

Solid curves are stable and dashed curves unstable. The middle panel tracks the fixed-frequency sensitivity of relative amplitude to cubic stiffness. The right panel follows two folds as the drive varies. Together they bound the three-solution region on this branch.

For $F=0.175$ and $\omega=2.22$ rad/s the three growth rates are **−0.04260, +0.09274 and −0.04020**. Time-domain variational integration agrees with Hill analysis to within $2.34\times10^{-8}$ at these states. [Model](demo/branch_stability.py) · [62 fold points](demo/results/reference/branch_stability/folds.csv) · [Independent checks](demo/results/reference/branch_stability/checks.csv)

## Run the examples

Use Python 3.11 or later. Figures and tables go to `demo/results/<case>/`. The Python snippet below runs just one rub peak with each derivative backend.

```bash
git clone https://github.com/tianshao1992/nhp.git
cd nhp
python -m pip install -e ".[demo,notebooks]"
python -m demo.rub_peaks --no-show
python -m demo.stiff_stops --refine --no-show
python -m demo.branch_stability --no-show
```

```python
from demo.rub_peaks import SEARCH, rotor

for backend in ("analytic", "ad"):
    problem = rotor(unbalance=80, mu=0.70, derivatives=backend)
    peak = SEARCH.solve(problem, 200.0)
    print(backend, f"{peak.frequency:.6f} rad/s", f"{peak.amplitude*1e6:.3f} μm")
```

Both calls return **200.088968 rad/s and 121.022 μm**. The frequency guess selects the local peak of interest. See the [model assembly](demo/rub_peaks.py) and [validation details](docs/showcase.md).

## Separate integration error from derivative error

With $\theta=\omega t$, harmonic balance replaces the periodic orbit by a vector $q$ of real Fourier coefficients, including the mean. At a fixed frequency, Newton iterations solve

$$
R(q,\omega)=A(\omega)q+F_N(q)-F_L(\omega)=0.
$$

The nonlinear force projection $F_N$ can dominate the error. In the [stiff gap experiment](docs/notebooks/01_gap_integration.ipynb), the contact interval spans just $0.002809$ radians at $k=10^8$ and $\omega=7.0464254$ rad/s. All 1,024 equally spaced phase samples miss it. Automatic differentiation of that sampled force also misses the contact contribution.

**Choose the integration rule first.** For `Gap` and `Friction`, `integration="event"` locates changes in contact state and integrates the force over the resulting intervals. This follows the piecewise projection approach of [Petrov and Ewins (2003)](https://doi.org/10.1115/1.1539868). For a regular switching phase $G(\theta_*,q)=0$, its motion satisfies

$$
\frac{\partial\theta_*}{\partial q}=-\frac{G_q}{G_\theta}.
$$

**Then choose the derivative backend** in `HBConfig`.

- [`"analytic"`](nhp/forces/analytic/) assembles hand-derived tangents and directional derivatives. For a continuous gap spring the force vanishes at contact onset, cancelling a first-order boundary term. Differentiating the tangent still requires moving endpoints.
- [`"ad"`](nhp/forces/auto/) uses PyTorch autograd. It starts from a numerically located event and recovers its implicit derivative in the computation graph. [Experiment 07](docs/notebooks/07_event_derivatives.ipynb) traces the calculation. At grazing, $G_\theta$ can vanish and the regular formula breaks down.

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

## Planned blade finite element study

The [matrix interface](docs/fem.md) reads ANSYS and Abaqus exports. A [lumped blade model](demo/1_blade_lumped.py) is available. A full blade FE example still requires matrices, contact mappings, loading and validation against linear modes and reduced responses. All three examples above use low-dimensional models.

## Petrov studies and related implementations

![Fundamental and second harmonic sweeps for five excitation amplitudes. The second harmonic has a corner at 3.4497 rad/s.](docs/figures/response_atlas.png)

These [computed responses](examples/2006_direct_resonance/README.md) use the oscillator from [Petrov (2006)](https://doi.org/10.1115/GT2006-90147), Fig. 4. Each color holds the excitation amplitude $a$ fixed. Both vertical scales are logarithmic. Dashed lines connect local maxima as $a$ varies. The break between $a=180$ and $181$ marks a step where additional solves could not establish a continuous peak trajectory.

At $a=400$ and $3.4497$ rad/s, a short interval of reverse slip appears near the orange diamond. [Experiment 06](docs/notebooks/06_nonsmooth_resonance.ipynb) locates the transition twice, first from the response slopes and then by solving for tangency to the friction limit.

```bash
python -m demo.compare_derivatives --repeat 11 --no-show
python -m examples.2006_direct_resonance.separation
python docs/figures/response_atlas.py
python -m unittest discover -s tests
```

The figure script combines the recomputed peak trajectories with the stored sweeps. The [2003 contact study](examples/2003_friction_interface/README.md) records phase and preload assumptions alongside 37 selected readings within their stated tolerances. The [paper catalog](examples/README.md) distinguishes partial reproductions, component checks and missing inputs. Industrial bladed-disc cases require additional matrices and interface data.

For smooth branches, try [implicit sensitivities](docs/notebooks/02_sensitivity.ipynb) and [Hill stability analysis](docs/notebooks/03_stability.ipynb). Hill analysis currently excludes friction elements with internal memory. For corners, [`PeakSearch`](nhp/peak_search.py) checks both sides of the peak and retries lost candidates with a local sweep. These checks are project extensions.

The [source comparison](docs/implementations.md) contrasts model assembly in NLvib, friction updates in tmdsimpy and residual differentiation in hb-ad. It covers implementation choices only. The linked tutorials and paper notes are primarily in Chinese.
