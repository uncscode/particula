# Why a precise pulse ratio can give the wrong volatility

A tracer may concentrate in particles that barely exchange molecules with air. Even precise measurements in both directions can then give a misleading estimate of volatility. The limitation of [paired pulses](transport.md) matters when particles change state.

## An enriched start matches both pulses

The effective saturation concentration ($C^*$, in µg/m³) describes equilibrium partitioning. We write $K$ for the model’s $C^*$ when all the dry organic host mass is accessible. At fixed dry mass concentration $M$, lowering $K$ raises the equilibrium particle fraction $M/(M+K)$. We test the [heated-sample estimate](measurement.md) as one possible value.

Let $a$ be the fraction of organic mass in fast particles and $b$ the fraction of the **initial particle tracer** in those particles. They need not agree. Let $k$ be the rate at which the full population would collect vapor without re-emission. Write $E$ for the fraction of a particle dose reaching gas and $U$ for the fraction of a gas dose reaching particles. With the slow particles closed, a unit vapor pulse has access to an absorbing mass $aM$. A unit particle dose puts only $b$ units into circulation. In the notation of the [transport model](transport.md),

$$
\dot x=ak\left(G-\frac{K/a}{M}x\right),\qquad
\frac{ME(t)}{U(t)}=b\frac{K}{a}.
$$

The second relation holds for positive times with the same first-order gas loss in both runs. The observations constrain $ak$, $K/a$ and $b$. A ratio that stays flat over time can still differ from $K$.

At 298 K and 200 nm we kept the two saturation concentrations from the uniform start and gave both populations a slow fraction.

| Parameter | Lower $K$ | Higher $K$ |
|---|---:|---:|
| $K$ for a fully accessible host (µg/m³) | 4.7863 | 13 |
| Fast host fraction $a$ | 0.22179 | 0.60240 |
| Initial fast tracer fraction $b$ | 0.22179 | 0.22179 |
| Accommodation probability | 1 | 0.30822 |
| $K/a$ (µg/m³) | 21.58 | 21.58 |
| Apparent $ME/U$ (µg/m³) | 4.7863 | 4.7863 |

For the higher-$K$ case, take 100 g of host containing 100 ng of particle tracer. The fast particles hold 22.18 ng in 60.24 g, or 0.368 ng/g. The slow particles hold 77.82 ng in 39.76 g, or 1.96 ng/g. This **5.32-fold enrichment** is an assumed starting condition. Neither the [thermal records](measurement.md) nor the [aircraft data](field.md) measure it.

Using the host fraction for both $a$ and $b$ would give $ME/U=13$ µg/m³. With the tracer allocation above, the ratio instead gives $13\times0.22179/0.60240\approx4.79$ µg/m³. An independent measurement of tracer per gram in each class would tell us which starting condition to use.

We chose the second accommodation probability to match $ak$ exactly. At 5 µg/m³ in a closed vessel both release 17.83% and take up 18.62% in 15 minutes. The equivalence holds at any host loading because $k$ scales with $M$. Changing the vapor wall loss in both experiments together leaves the equivalence intact. We checked all four phase histories at five loadings from 2.5 to 50 µg/m³ with zero loss and vapor lifetimes of 10 and 30 minutes. A two-rate analytic solution and the discrete propagator agree to within $10^{-8}$ of the dose.

The same equations also give **identical forecasts** during dilution if the initial gas, fast and slow-particle tracer inventories agree and the slow particles stay closed. For the common start below, both retain 85.1% per initial particle dose, or 43.5% per total dose, after three hours. If each population starts with $b=a$ and $G/P=K/M$, their starting states already differ. The resulting gap of 25.6 percentage points per initial particle dose can be explained by the initial inventories alone.

## Selective evaporation can produce the required enrichment

The two populations need different preparation histories. Start the higher-$K$ host with a uniform particle dose, no vapor and no wall loss. While slow particles stay closed, the fast particles alone approach equilibrium. At $M=5$ µg/m³ the gas fraction approaches

$$
\frac{aK_H}{aM+K_H}=0.48908.
$$

After one minute the calculated gas fraction is 0.130. After 30 minutes it is 0.489, leaving 22.2% of particle tracer in fast particles and a 5.31-fold enrichment in slow particles. With slow diffusion at $2.08\times10^{-21}$ m²/s the 30-minute values shift to 0.506, 23.7% and 4.88-fold. The calculation carries the resulting concentration profiles into dilution.

Now start the lower-$K$ aerosol with uniform particle tracer and its equilibrium gas fraction of 0.489. It then has the same limiting inventories as the higher-$K$ aerosol. Giving both the same gas-free preparation would fail to match them. Measure gas and particle tracer during the first minutes to test for that difference in history.

## Finite diffusion breaks the exact match

We gave the slow class a finite diffusivity. To choose scales, we used [Gerrebos et al. (2025), Figures 1 and 4](https://doi.org/10.1039/D5EA00084J). Their smoldering pine particles had two phases. Under dry conditions the estimated viscosity was about $10^4$ Pa s when fresh, $10^7$ Pa s after 1.3 days of equivalent oxidation and at least $3\times10^8$ Pa s after about five days. At roughly 50% relative humidity the aged inner phase reached $10^3$ Pa s or less.

These measurements concern the interior of another aerosol. Our two populations are externally mixed. We use the viscosity values only to set the scale of a perturbation. Applying Stokes–Einstein at 298 K with a 0.35 nm molecular radius gives the following sensitivity. Diffusion in highly viscous material may be faster than this estimate.

| Viscosity used (Pa s) | Slow-class diffusion (m²/s) | Largest signal difference, closed | With 10 min vapor lifetime |
|---:|---:|---:|---:|
| $10^4$ | $6.24\times10^{-17}$ | 24.3 points | 19.6 points |
| $10^7$ | $6.24\times10^{-20}$ | 14.6 points | 4.9 points |
| $3\times10^8$ | $2.08\times10^{-21}$ | 3.75 points | 1.04 points |

*Maximum absolute difference over both measured phases and both pulse directions, sampled from 1 s to 1 h at 5 µg/m³. Points refer to percentages of the starting dose. A small maximum permits overlap under bounded errors. Repeated observations with independent errors could still resolve the curves.*

At the fresh-material scale the ambiguity largely disappears. We therefore used the high-viscosity case for the dilution test. Even at that viscosity, the two pulses differ measurably in an ideal instrument.

## A change in mobility exposes different equilibrium fractions

For both populations we start with one unit of particle tracer, 0.22179 of it fast, and 0.95726 units of vapor. This puts the fast material in equilibrium in both populations. The higher-$K$ population has excess tracer trapped in its slow particles. The dry host falls from 5 to 1.38 µg/m³ over three hours. Temperatures, diameters and initial inventories are identical.

We first keep the slow-class diffusivity at $2.08\times10^{-21}$ m²/s. We then repeat the calculation, raising it to $6.24\times10^{-16}$ m²/s for the last hour. We hold $K$ fixed to isolate mobility.

![Faster diffusion after two hours separates the trajectories. The two model endpoints differ by 4.6 percentage points without the change and 25.3 points with it.](../../../images/xie-matrix/access.webp)

*The vertical line marks the imposed change in the slow particles. The plotted fraction divides particle tracer per conserved diluent by its initial value. As fractions of the common initial **total** dose, the endpoints after faster diffusion are 22.7% and 9.8%.*

Most of the final separation has a simple explanation. Once both interiors mix, the particle fraction approaches $M/(M+K)$. At 1.38 µg/m³ this is about 0.22 and 0.096. The dynamic calculation retains a little more because the mass is still falling. The lower-$K$ case returns to the same 44.5% retention as the fully mobile comparison because both approach the same equilibrium. With separate equilibrium starts instead of the common inventory, the gap falls to 9.2 percentage points when particles open.

| Change in the final hour | Lower $K$ case | Higher $K$ case | Difference in points |
|---|---:|---:|---:|
| Slow throughout | 79.6% | 75.0% | +4.6 |
| Faster diffusion | 44.5% | 19.2% | +25.3 |
| Increase diffusion over 30 minutes | 44.5% | 19.2% | +25.3 |
| Increase radius 10% alone | 79.8% | 75.3% | +4.5 |
| Faster diffusion and 10% growth | 44.4% | 19.1% | +25.3 |
| Same changes and set both $K$ values to 13 | 18.9% | 19.1% | −0.2 |
| Same changes and multiply the two original $K$ values by 2 and 0.5 | 24.8% | 35.3% | −10.5 |

*All values use the initial particle dose. Growth acts on radius at fixed particle number per diluent and dry mass. The last two rows change $K$ on that dry-mass basis.*

An alternative solver uses the diffusion sphere's analytical step response. Its modes have weights $6/(\pi j)^2$ and decay rates $D(\pi j/r)^2$ for positive integers $j$. We couple their surface concentration to gas by flux balance, treat the residual high-frequency weight as instantaneous and advance by backward Euler. With 2,048 modes and 4,320 steps it agrees with the 96-shell, 480-step calculation to within 0.005 percentage points at all four plotted endpoints. Doubling the shell count from 48 while doubling the step count changes those endpoints by less than 0.016 points.

## Measure the source before changing humidity

Measure gas and particle tracer at the source. Then repeat the [vapor experiment](experiment.md) on matched aliquots equilibrated at low and moderate humidity. Track water uptake, size, phase morphology and tracer distribution across particles. Measure partitioning independently in each state. Keep humidity steady during each pulse. The [capacity bound](experiment.md) requires a stable host throughout the measurement. It would be invalid across the jump in diffusion.

A size series could test the assumed surface exchange rate without changing humidity. Keeping accommodation fixed, changing diameter to 1 µm produces up to a 3.13 point difference in uptake at 5 µg/m³ in the closed, fully blocked limit. Allowing accommodation to vary by size can restore the match. Independent constraints on composition and surface exchange determine how informative that series would be.

If water changes affinity enough to equalize the partition constants, a humidity step will tell us little about dry $K$. We would report the partitioning in each measured state and leave the dry mechanism unresolved.

[Return to the study](index.md) · [Reproduce the calculations](replay.md)
