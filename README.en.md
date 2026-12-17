<p align="center"><img src="docs/figures/nhp-resonance.png" width="300" alt="nhp"></p>

# nhp · Nonlinear harmonic balance in PyTorch

[中文](README.md) · [Documentation](docs/README.md) · [Numerical experiments](docs/notebooks/README.md) · [Petrov studies](examples/README.md)

**When does a friction damper turn a smooth resonance into a sharp corner?** `nhp` solves for periodic motion in mechanical systems with multiple degrees of freedom. It exposes the contact intervals, Fourier coefficients and derivatives needed to investigate questions like this one.

![Fundamental and second harmonic sweeps for five excitation amplitudes. The second harmonic has a corner at 3.4497 rad/s.](docs/figures/response_atlas.png)

These [computed responses](examples/2006_direct_resonance/README.md) use the oscillator from [Petrov (2006)](https://doi.org/10.1115/GT2006-90147), Fig. 4. Each color holds the excitation amplitude $a$ fixed. Both vertical scales are logarithmic. Dashed lines connect local maxima as $a$ varies. The break between $a=180$ and $181$ marks a step where additional solves could not establish a continuous peak trajectory.

At $a=400$ and $3.4497$ rad/s, a short interval of reverse slip appears near the orange diamond. [Experiment 06](docs/notebooks/06_nonsmooth_resonance.ipynb) locates the transition twice, first from the response slopes and then by solving for tangency to the friction limit.

## Run a two-mass oscillator

Use Python 3.11 or later. From the repository root, install the package with the plotting and notebook dependencies.

```bash
python -m pip install -e ".[demo,notebooks]"
python -m demo.workflow --derivatives analytic --no-show
```

![Two unit masses coupled by a spring. The first mass meets a unilateral stop after one unit of travel.](docs/figures/gap_model.svg)

The coupling spring contributes $+4$ to both diagonal entries of $K$ and $-4$ to the off-diagonals. The stop adds a restoring force $2\max(x_1-1,0)$ on the first mass. All degree-of-freedom indices in Python start at zero.

```python
from nhp import FrequencySweep, HarmonicBalance, HarmonicLoad, HBConfig, Model, PeakTrack
from nhp.forces import Gap

model = Model(K=[[40, -4], [-4, 80]], C=[[0.4, 0], [0, 0.6]], M=[[1, 0], [0, 1]])
load = HarmonicLoad((0,), sine=10)
stop = Gap((0,), g=1, k=2, integration="event")
config = HBConfig(harmonics=3, samples=256, derivatives="analytic")
problem = HarmonicBalance(model, load, stop, config)

curve = FrequencySweep(start=4, stop=8, arc_len=0.15, endpoints=True).solve(problem)
assert curve.failure is None, curve.failure
i = curve.harmonic_amplitude(dof=0, harmonic=1).argmax()
track = PeakTrack("k", start=2, stop=4, frequency=curve.values[i], arc_len=0.5)
peaks = track.solve(problem, coefficients=curve.coefficients[i])
for point in (peaks[0], peaks[-1]):
    print(point.parameter, float(point.frequency), point.amplitude)
```

The pseudo-arclength sweep supplies an initial guess. `PeakTrack` corrects the peak frequency and follows the stationary point as the stop stiffens. The fundamental peak moves from **6.338814 to 6.388557 rad/s**. Keep the sweep in continuation order. Sorting by frequency can connect distinct parts of a folded response.

![Computed frequency responses and the peak trajectory under changes in stop stiffness](demo/results/reference/workflow.png)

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

## Reproduce and extend

```bash
python -m demo.compare_derivatives --repeat 11 --no-show
python -m examples.2006_direct_resonance.separation
python docs/figures/response_atlas.py
python -m unittest discover -s tests
```

The figure script combines the recomputed peak trajectories with the stored sweeps. The [2003 contact study](examples/2003_friction_interface/README.md) records phase and preload assumptions alongside 37 selected readings within their stated tolerances. The [paper catalog](examples/README.md) distinguishes partial reproductions, component checks and missing inputs. Industrial bladed-disc cases require additional matrices and interface data.

For smooth branches, try [implicit sensitivities](docs/notebooks/02_sensitivity.ipynb) and [Hill stability analysis](docs/notebooks/03_stability.ipynb). Hill analysis currently excludes friction elements with internal memory. For corners, [`PeakSearch`](nhp/peak_search.py) checks both sides of the peak and retries lost candidates with a local sweep. These checks are project extensions.

The [source comparison](docs/implementations.md) contrasts model assembly in NLvib, friction updates in tmdsimpy and residual differentiation in hb-ad. It covers implementation choices only. The linked tutorials and paper notes are primarily in Chinese.
