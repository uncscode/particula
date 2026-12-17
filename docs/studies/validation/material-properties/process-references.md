# Independent process reference equations

The original scientific baseline used revision `894f60350` as its branch base.
Measurements below use Python 3.12, float64 CPU calculations; CUDA checks use
an NVIDIA RTX 5060 with driver 615.78.08. They verify implementation and
numerical limits, not agreement with independent laboratory measurements.

## Independent reference definitions

Exact dilution uses the solution `c(t)=c(0) exp(-Qt/V)` in
`particula/dynamics/tests/dilution_test.py`, including distinct gas and particle
updates and preserved per-particle properties.

### Compare dilution before and after growth

A maintained vapor supply gives the shortest growth time. In a closed box,
[uptake depletes the vapor](../../../theory/dynamics/condensation-equations.md#how-much-vapor-remains-at-a-given-radius).
Flushing the box with clean air slows growth further. Both dilution orders
approach the same target radius at the same time, although diluting first
gives a smaller error at each resolution tested here.

The calculation starts with identical spheres of radius 1 µm and density
1,000 kg/m³. The initial vapor concentration is 10⁻⁵ kg/m³ and the particle
number density is 10⁹ m⁻³. The transport calculation uses 298.15 K,
101,325 Pa, a molar mass of 0.018 kg/mol, a diffusivity of 2 × 10⁻⁵ m²/s
and a prescribed viscosity of 1.8 × 10⁻⁵ Pa s. Zero surface vapor
pressure isolates transport. Integrating `dt/dr` independently gives the time
to radius 1.2 µm. In the closed box, gas depletion is determined by species
conservation. The quadrature uses its own transport equation.

For the last two rows, the same dilution coefficient applies to particles
and gas. Set `k = 0.2 / T`, where `T = 1.37856539 s` is the closed-box
growth time. The effective time for growth is `(1 − exp(−kt)) / k`.
Setting this equal to T gives a physical duration of `−ln(0.8) / k`,
about 1.53809 s. Each row divides its full duration into equal steps.

| Case | Duration (s) | Radius error, 16 steps | 32 steps | 64 steps |
| --- | ---: | ---: | ---: | ---: |
| Fixed reservoir | 1.16232227 | 0.00110597 | 0.000553773 | 0.000277082 |
| Closed box | 1.37856539 | 0.000808400 | 0.000405070 | 0.000202747 |
| Dilution before growth | 1.53808988 | 0.000276841 | 0.000134724 | 0.000066437 |
| Dilution after growth | 1.53808988 | 0.00186326 | 0.000929738 | 0.000464395 |

Each error is the absolute distance from 1,200 nm divided by the initial
radius of 1,000 nm. At 64 steps, dilution before growth gives
0.000066437 × 1,000 nm ≈ 0.0664 nm. Dilution after growth gives 0.4644 nm.
Both fall below the predeclared limit of 0.002 × 1,000 nm = 2 nm.

For each halving of the timestep, divide the finer error by the preceding
coarser error. Each ratio must be below 0.6. The 32-to-16 and 64-to-32
ratios are 0.4866 and 0.4931 with dilution first, and 0.4990 and 0.4995
with growth first. All four pass. The [material budget check](process-references/qualification.md#reproduction-and-remaining-gates)
uses a relative tolerance of `2e-14` for the closed and diluted cases.
These smooth growth results leave accuracy near stiff equilibrium untested.
Repeat the refinement for your conditions before choosing an order.

### Constant-kernel coagulation

The finest grid best reproduces the size spectrum and conserves mass most
closely. The middle grid comes closest to the exact total number. A check
of number alone would miss how the particles redistribute across sizes.

Every pair has the same kernel $K=10^{-15}$ m³/s. Starting with
$N_0=10^9$ m⁻³, the [number balance](../../../theory/dynamics/brownian-coagulation.md#how-long-does-it-take-to-halve-the-number-concentration)
gives $\tau=K N_0 t/2=0.1$ after 200,000 s. The exact concentration is
$N(t)=N_0/(1+\tau)\approx 9.09\times10^8$ m⁻³.

The initial number distribution is exponential in particle mass. Let
$m_0$ be the mass of a sphere of radius $r_0=100$ nm and density
1,000 kg/m³. The exact number concentration per unit mass evolves as

$$
n_m(m,0)=\frac{N_0}{m_0}e^{-m/m_0},\qquad
n_m(m,t)=\frac{N_0}{m_0(1+\tau)^2}
\exp\left[-\frac{m}{m_0(1+\tau)}\right].
$$

The solver works in radius. To preserve the number in each interval,
use $n_r\,dr=n_m\,dm$. Since $m=m_0(r/r_0)^3$, multiply $n_m$ by the
Jacobian $dm/dr=3m_0r^2/r_0^3$ to obtain $n_r$ in m⁻⁴.

Each grid spans 1 nm to 1 µm and uses 100 equal timesteps. The test
integrates over radius with the trapezoidal rule.

- The number error is the absolute fractional difference from the full
  analytic $N(t)$. On the 512-node grid, the discrepancy is
  $0.000062065\times N(t)$, about 56,400 particles per m³.
- The mass error measures the absolute fractional change in the integral
  of $m n_r$ relative to the initial mass concentration on the same grid.
- The spectrum error integrates the absolute difference between the two
  radius densities and divides by $N_0$. Excesses at one size cannot
  cancel deficits at another.

| Radius nodes | Relative number error | Relative mass error | Integrated spectrum error/N0 |
| ---: | ---: | ---: | ---: |
| 128 | 0.000318886 | 0.000089594 | 0.000163057 |
| 256 | 0.000013571 | 0.000021436 | 0.000124353 |
| 512 | 0.000062065 | 0.000004905 | 0.000117116 |

The [regression test](process-references/qualification.md#reproduction-and-remaining-gates)
requires all three finest-grid errors to fall below 0.002 and the spectrum
error to decrease from 128 to 512 nodes. Holding the timestep fixed leaves
the time integration error unresolved. Separate PMF and PDF tests check
mass quadrature for uniform composition and track errors in individual
species when composition varies with size.

### Removal and pair sampling

Removal sampling separately varies 128/512 represented slots and 16/64 seeds
at fixed physical population. With hazard 0.7 s⁻¹, the independent survival
probability is exp(-0.7); variance of the ensemble-mean fraction is
p(1-p)/(slots*samples). Five-standard-error mean bounds, predeclared variance
bounds and per-material removed-plus-retained budgets pass all four cases.
This qualifies removal sampling, not arbitrary coagulation sampling workloads.

The existing resolved coagulation pair test uses 4000 trials for each of
interpolated, radius-callable and index-callable kernels. The independent
probability is K*dt/V=0.2 and the mean must lie within five binomial standard
errors. This resolves the earlier same-bin self-pair concern for that regime.
The sampler caps trials at ten times the larger bin population and allows each
donor only one collision per step. Its endpoint estimate is not a proven upper
bound for arbitrary non-monotone custom kernels. Large timesteps, capped
probabilities above one and such unqualified kernels are excluded from this
baseline's kinetic accuracy claim; reduce timestep and establish ensemble
convergence for a chosen workload. These limitations do not invalidate the
separate resolved species conservation tests.
