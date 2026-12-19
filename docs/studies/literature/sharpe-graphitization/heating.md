# Can the outlet stop changing while the heater makes residue?

Yes, if evaporation and conversion are nearly complete by the first measurement.
In one simulation, **78% of the residue** at 3.1 seconds formed in the heater.
From 0.9 to 9.4 seconds, the outlet volume stayed within 0.8% of its 3.1-second value.

We first let all vapor escape.
We then allowed vapor to return and asked whether comparing particle sizes could reveal conversion.

## A field check supplies the times

[Poulain et al. (2014), Appendix A](https://acp.copernicus.org/articles/14/10145/2014/acp-14-10145-2014.pdf#page=12) compared two instruments sampling ambient aerosol in Leipzig at a heater setting of 300 °C.
The reference instrument ran at 3 L/min and the other at four different flows.
The authors assessed evaporation efficiency by comparing the outlet volume of particles smaller than 800 nm.

| Variable flow (L/min) | Minimum time (s) | Published volume ratio, mean ± SD | Evaporation model | Conversion model |
|---:|---:|---:|---:|---:|
| 10 | 0.9 | 1.05 ± 0.08 | 1.0006 | 1.0047 |
| 5 | 1.9 | 1.00 ± 0.12 | 1.0000 | 1.0023 |
| 3 | 3.1 | 1.00 ± 0.09 | 1.0000 | 1.0000 |
| 1 | 9.4 | 1.03 ± 0.13 | 1.0000 | 0.9925 |

*The field ratios compare instruments (Table A1).
The simulated ratios compare each mixture with itself at 3.1 seconds.
We used only the field test’s four minimum residence times, without fitting the ambient aerosol, flow profile, or temperature history.*

![The published mean outlet volume ratios are near one across four flows. Both fast models give nearly constant volume. A change in conversion activation energy makes the simulated ratio fall with heating time.](../../../images/sharpe-graphitization/time.webp)

*The left panel shows field means and standard deviations.
The right panel shows simulations at the indicated durations.
The dotted curve raises the activation energy for conversion from 100 to 120 kJ/mol while holding the rate at 300 °C fixed.*

One reason to choose 300 °C is to limit charring, a concern also discussed by [Birmili et al.](https://doi.org/10.5194/essd-8-355-2016) and [Yang et al.](https://doi.org/10.5194/acp-25-8637-2025).
A flow check can detect changes in outlet volume but cannot trace the remaining carbon to its source.
The reported standard deviations describe scatter, so we do not use them as uncertainties on the means or to test the simulations.

## How particles lose and retain material

We model spherical particles at one atmosphere and express each mass as a fraction of the initial particle mass $m_0$.
The total fraction remaining is $m=f+a+c$, where $f$ is the stable material present at entry, $a$ is the volatile parent still in the particle, and $c$ is the retained conversion product.
At entry, $a=1-f$ and $c=0$.
For uniform, constant density $\rho$, the radius follows $r=r_0m^{1/3}$.

For vapor diffusivity $D$, molar mass $M$, absolute temperature $T$, and gas constant $R$, Particula gives the Knudsen number

$$
\mathrm{Kn}=\frac{3D}{r\sqrt{8RT/(\pi M)}} .
$$

Particula uses $\mathrm{Kn}$ and the accommodation coefficient $\alpha$ to compute the Fuchs–Sutugin correction $F$ and transport coefficient $K=4\pi rDF$.
For surface tension $\sigma$ it gives the Kelvin length $\ell=2\sigma M/(\rho RT)$.
We calculate the surface vapor concentration $C_s$ in kg/m³ and the net outward transfer rate $J$ in fractions of initial particle mass per second.

$$
C_s=C^*_h\frac{T_h}{T}
\exp\left[\frac{H}{R}\left(\frac{1}{T_h}-\frac{1}{T}\right)+\frac{\ell}{r}\right]\frac{a}{m},
\qquad J=\frac{K}{m_0}(C_s-C_g).
$$

Here $C^*_h$ is the pure parent’s flat-surface saturation concentration at $T_h=573.15$ K, $H$ is its enthalpy of vaporization, and $a/m$ is its ideal mass-based activity.
Vapor returns to the particle when the surrounding concentration $C_g$ exceeds $C_s$.
We use SI units internally.

Bulk conversion competes for the same parent material.
Its first-order rate coefficient $k(T)$ is independent of size and equals $k_h$ at $T_h$.
Let $E$ denote the activation energy and $Y$ the retained mass yield.

$$
k(T)=k_h\exp\left[\frac{E}{R}\left(\frac1{T_h}-\frac1T\right)\right],
\qquad \dot a=-J-ka,\qquad \dot c=Yka.
$$

Unretained conversion products leave the system at rate $(1-Y)ka$.
Only parent vapor can return.
In the main examples $Y=1$, $\rho=1200$ kg/m³, $\sigma=0.03$ N/m, $H=100$ kJ/mol, and $D=D_0(T/298.15\,{\rm K})^{1.75}$.

We raise the temperature linearly from 298.15 to 573.15 K over the first 20% of each residence time and hold it there for the remaining 80%.
The time and loading comparisons end at the hot outlet.
They omit cooling, particle temperature lag, particle deposition on walls, internal diffusion, and shape changes.
A real measurement requires assessing each effect.

### Fast evaporation into clean gas

We first let all evaporated material escape by setting $C_g=0$.
We use $M=0.200$ kg/mol, $D_0=3\times10^{-6}$ m²/s, and $\alpha=0.1$.
Particles with diameters of 100, 200, and 400 nm each account for one third of the inlet volume.
At constant density, the mean of the three retained mass fractions equals the fraction of inlet volume remaining.

| Model | Stable fraction at entry | $C^*_h$ (mg/m³) | $k_h$ (s⁻¹) | $E$ (kJ/mol) |
|---|---:|---:|---:|---:|
| Evaporation | 0.46 | 100 | 0 | — |
| Competing conversion | 0.10 | 60 | 6.58715 | 100 |

We chose fast processes and adjusted $k_h$ to match total retention at 3.1 seconds.
The rates are illustrative and independent of the [heated grids](evidence.md).

At 3.1 seconds the conversion model retains 0.301, 0.450, and 0.629 in order of increasing diameter.
Larger particles lose parent material more slowly per unit mass, leaving more available for conversion.
The mean retained fraction is **0.460**, although only 0.100 was stable at entry.
Assigning the entire residue to initially stable material overstates that inventory by a factor of 4.6.
Changes in bonding that leave the total mass unchanged could still go undetected.

Setting the activation energy for conversion equal to the enthalpy of vaporization helps keep the two processes in balance during the ramp.
Changing only the activation energy makes the time trend clearer.
From 0.9 to 9.4 seconds the outlet ratio falls from 1.044 to 0.926 at 120 kJ/mol and rises from 0.956 to 1.073 at 80 kJ/mol.
Each ratio uses its own 3.1-second reference.
Evaporation alone also gives a time trend if we lower its reference saturation concentration to 30 mg/m³.
The ratio then reaches 1.073 at 0.9 seconds.

The inlet size distribution also changes the total.
We replaced the equal volume shares with the mass weights of 100 populated X2 mobility bins from the [Morales archive](https://doi.org/10.4231/XR71-ZM27).
The same synthetic conversion model now retains 0.592 at 3.1 seconds.
Reconstructing the weights from particle number times diameter cubed gives 0.596.
Omitting the last bin, which carries 25% of the tabulated mass, reduces retention to 0.550.
The archive reports yields per volume of condensate, so it supplies relative weights without fixing the airborne mass concentration.

## Can evaporation with vapor return reproduce the size effect?

At equal particle counts and density, the 400 nm feed carries eight times the mass of the 200 nm feed.
The larger particles can therefore supply more vapor to slow their own evaporation.

[Cappa](https://doi.org/10.5194/amt-3-579-2010) modeled evaporation and condensation in thermodenuders, [Saleh et al.](https://doi.org/10.5194/amt-4-571-2011) tested conditions with little recondensation, and [Karnezi et al.](https://doi.org/10.5194/amt-7-2953-2014) studied how to constrain volatility estimates.
Could two new mixtures, one with conversion and one without it, reproduce three hot-outlet results from the fast conversion model?

We ran each size in an isolated, initially vapor-free parcel at fixed pressure.
For inlet mass concentration $L$ at $T_0=298.15$ K, let $g$ be the mass of parent vapor divided by the initial particle mass in the parcel.
As the carrier gas expands, $C_g=L(T_0/T)g$.
We integrate $\dot g=J-\lambda g$ and track vapor lost to walls at rate $\lambda g$.
The primary comparison uses $\lambda=0$.

After exploring parameter choices, we fixed diffusivity, accommodation, and molar mass for each fit.
For evaporation alone we solved for $f$, $C^*_h$, and the number concentration common to both sizes.
For conversion we held that concentration fixed, chose $C^*_h$, and solved for $f$, $k_h$, and $E$.
With three adjustable quantities for three targets, the agreement demonstrates feasibility without independently validating either mixture.

| Quantity | Evaporation | With conversion |
|---|---:|---:|
| Stable fraction at entry | 0.42616 | 0.08648 |
| $C^*_h$ (mg/m³) | 7.018 | 400 |
| $M$ (kg/mol) | 0.16 | 0.20 |
| $D_0$ (m²/s) | 0.000006 | 0.000003 |
| $\alpha$ | 1 | 0.01 |
| $k_h$ (s⁻¹) | 0 | 4.900 |
| $E$ (kJ/mol) | — | 133.51 |

At 289,469 particles/cm³ the 200 and 400 nm feeds carry 1.455 and 11.640 mg/m³, respectively.
Both fits use the same loadings and thermal histories.
Yet the initial stable fractions differ by 34 percentage points and the pure-parent saturation concentrations by a factor of 57.

| Diameter and exposure | Inlet load (mg/m³) | Evaporation | With conversion |
|---|---:|---:|---:|
| 200 nm, 0.9 s | 1.455 | 0.4523 | 0.4523 |
| 400 nm, 0.9 s | 11.640 | 0.6302 | 0.6302 |
| 400 nm, 9.4 s | 11.640 | 0.6262 | 0.6262 |
| 400 nm, 0.9 s after dilution | 1.455 | 0.4642 | 0.6256 |
| 400 nm, 9.4 s after dilution | 1.455 | 0.4526 | 0.5749 |
| 200 nm, 0.9 s at higher loading | 11.640 | 0.6245 | 0.4605 |

*The last two columns give the fraction of inlet particle mass remaining at the hot outlet.
We matched the first three rows and predicted the last three without refitting.*

Eightfold dilution of the 400 nm feed separates the short-run predictions by **16.14 percentage points**.
We chose high concentrations to favor vapor return.
They need not represent typical field conditions.

At the original 400 nm loading, gross vapor uptake over 9.4 seconds reaches 7.66 times the initial particle mass in the evaporation model.
Molecules can evaporate and return repeatedly.
Only 0.626 of the initial mass remains at the outlet.

Vapor loss to walls changes both predictions.
At $\lambda=0.1$ s⁻¹ the long-run retained fraction falls to 0.536 for evaporation alone and 0.608 with conversion.
At 1 s⁻¹ the corresponding fractions are 0.427 and 0.576.
An unknown vapor sink can change which model looks plausible.

## When even many sizes give the same answer

Suppose conversion and evaporation share a rate-limiting transport step that consumes parent material at frequency $h$.
If 40% becomes stable and 60% escapes, the mixture that starts with 10% stable material retains the following fraction.

$$
0.10+0.90[0.40+0.60\exp(-\int h\,dt)]
=0.46+0.54\exp(-\int h\,dt).
$$

The right-hand side also describes a mixture with 46% stable material at entry and pure evaporation at frequency $h$.
Both mixtures follow the same mass and radius histories, so a common frequency that depends on those quantities remains consistent throughout.
We verified this identity separately for 819 combinations of size, peak temperature, and hold time.
This check includes one-second heating and cooling ramps with no vapor return.
The microscopy data do not require this special coupling.
It illustrates why a mass-only test must specify the reactions it can detect.

## Numerical checks

For evaporation into clean gas, we used 384 exponential midpoint steps per segment, concentrating steps near the end of the ramp and the start of the hold.
Halving the resolution in the 819-case check changed mass fractions by at most 0.000008.
An independent fourth-order Runge–Kutta calculation agreed within 0.000001 for the primary time comparison.

For the runs with vapor return, we tracked the gas inventory explicitly with adaptive DOP853 integration at relative tolerance $10^{-9}$ and absolute tolerance $10^{-11}$.
A separate fourth-order Runge–Kutta calculation inferred the gas inventory by mass conservation.
Retained and converted fractions agreed within $10^{-7}$ across the reported loading and wall-loss settings.

To check the scale of coagulation, we sampled Particula Brownian kernels for equal-size particles over 12 temperatures and 25 masses.
At the matched number concentration $N$, the largest sampled $K_{\rm Brownian}Nt/2$ was below 0.00154.
It reached 0.00172 for the higher-loading 200 nm prediction.
These estimates support neglecting coagulation in the worked examples.

How much vapor can return between the hot outlet and the detector?

[Follow both models through cooling](decision.md), [repeat the dilution calculation](dilution.py), or [return to the main comparison](index.md).
