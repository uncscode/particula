# A chamber test that starts with labeled vapor

Start with a host containing no labeled tracer. Introduce the label as vapor and measure the gas and particle amounts together. A large enough particle signal can reject a proposed upper limit on equilibrium capacity without assuming that the experiment reached equilibrium. Starting in air removes the [initial allocation problem](access.md). Attributing excess capacity to a specific molecular interaction takes more information.

## Integrated vapor exposure bounds particle uptake

We use the effective saturation concentration ($C^*$, in µg/m³) to describe equilibrium partitioning. Let $K$ denote the model’s $C^*$ for a fully accessible host of dry organic mass concentration $M$. The equilibrium particle-to-gas ratio is then $M/K$. At fixed $M$, a lower $K$ means greater particle capacity. The [heated-sample values](measurement.md) provide candidate inputs for this test.

Let $G(t)$ be the vapor concentration of the label and $\mathbf x(t)$ its nonnegative concentrations in exchangeable particle compartments. Summing the particle compartments gives $P(t)$. Assume trace concentrations, linear transport and a fixed host. Write

$$
\dot{\mathbf x}=B\mathbf x+\mathbf kG,\qquad \mathbf x(0)=0.
$$

The particle operator $B$ has nonnegative off-diagonal entries and all modes decay when the gas concentration is held at zero. Completely inaccessible regions contain no label and can be left out. Then $-B^{-1}=\int_0^\infty e^{Bt}\,dt$ has nonnegative entries. Integrating up to time $T$ gives

$$
\int_0^T P\,dt =
\mathbf 1^\mathsf{T}(-B^{-1})
\left[\mathbf k\int_0^T G\,dt-\mathbf x(T)\right]
\le C\int_0^T G\,dt .
$$

Here $C=\mathbf 1^\mathsf{T}(-B^{-1})\mathbf k$ is the stationary particle capacity per unit of gas. With only bulk absorption, $C\le M/K$ for the [host model](transport.md). A fixed particle sink can only reduce this capacity. Gas loss to the walls changes $G(t)$, which we measure. The inequality requires no vapor wall-loss correction. It does require representative gas sampling throughout the exposure.

Integrated concentrations have a long history in [partition measurements](https://pubmed.ncbi.nlm.nih.gov/3668804/). [Ye et al. (2016)](https://doi.org/10.1073/pnas.1604536113) used isotope contrasts to study exchange between organic particles. Here the terminal inventory makes a finite sample useful as a one-sided test.

## At 10 µg/m³ of dry host, compare the particle and gas signals directly

Choose one matrix and one primary observation window before the experiment. Target 10 µg/m³ of stable dry organic host at 298 K and demonstrate an upper bound of 11 µg/m³. The reference family has $K\ge11$ µg/m³. We used the lower end of the reported $13\pm2$ range for levoglucosan summarized by [Zhang et al. (2024)](https://doi.org/10.1021/acs.estlett.4c00608). We chose 11 as a design threshold. Applying a pure-compound value to a mixture requires a separate check of solvent mass and composition.

For this family $C\le1$. Collect one channel for particles and another for total label in parallel. Denote their window means, divided by the nominal injected vapor concentration, by $\bar P$ and $\bar T$. Test

$$
S=2\bar P-\bar T=\bar P-\bar G\le0 .
$$

An excess that clears the bias and sampling allowances rejects this family of bulk-only models. A small value cannot establish a high $K$. Diffusion, wall loss or weak accommodation may keep the particle response small.

## With 1% shared error, 16 preparations give 87–97% simulated power

We simulated a vapor dose of 50 ng/m³ at 298 K, a 20-minute collection and a 10-minute gas wall lifetime. [Bertrand et al. (2018)](https://doi.org/10.5194/acp-18-10915-2018) explored 5 to 90 minutes for biomass-burning markers. The chosen lifetime is a stress case. At the Douglas fir value of 4.79 µg/m³ (W1c), the planar trace model gives $S=0.199$. A separate native Particula calculation gives 0.190 after including a finite dose, curvature and a tracer mass of 168.14 g/mol to represent a carbon-13 label. We hold $K$ and gas diffusivity fixed across isotope choices.

![Thermal input choices change the sign of the predicted score for W1b and W1c. Greater shared calibration error lowers the probability of detecting a positive score.](../../../images/xie-matrix/precision.webp)

*Left, simulated mean particle minus gas signal as a percentage of dose. The color fits use the [published figure key](measurement.md) as a sensitivity test. Right, probability of rejecting the reference family under two low-$K$ scenarios. The percentages in the key are channel calibration standard deviations relative to dose. Bars are 95% Wilson intervals on simulation frequencies.*

Each channel has independent Gaussian run error with standard deviation 0.05 of dose and a separate Gaussian calibration offset shared across preparations. We assume independent offsets between channels. With shared standard deviation $s$ and $n$ preparations, the standard deviation of the mean score is $\sqrt{5(s^2+0.05^2/n)}$. We also allow a combined systematic score shift of up to 0.03 in either direction. This puts the worst reference mean at +0.03 and shifts the low-$K$ predictions down by 0.03. A pilot must demonstrate these assumed error budgets.

For each sample size and calibration level, we used Particula's experimental design functions to calibrate the 96th percentile of the adverse reference distribution. We then ran independent sets of 30,000 virtual campaigns for calibration checks and each alternative. We required the upper Wilson limit for false rejection to stay below 5% and the lower limit for power to exceed 80%.

| Preparations | Shared error | Threshold on $S$ | False rejection | W1c power | F11 power |
|---:|---:|---:|---:|---:|---:|
| 8 | 1% | 0.110 | 4.0% | 86.3% | 68.4% |
| 12 | 1% | 0.100 | 3.8% | 93.8% | 79.7% |
| 16 | 1% | 0.0925 | 4.2% | 96.9% | 86.7% |
| 16 | 2% | 0.123 | 3.9% | 75.6% | 56.7% |

*W1c and the fiberboard filter F11 (5.25 µg/m³) represent alternative choices for a single experiment. Testing both and selecting the larger response would require a new calibration. The intervals quantify Monte Carlo precision only.*

At 16 preparations and 1% shared error the upper false rejection limit is 4.45% and the lower F11 power limit is 86.3%. The analytical Gaussian cutoff is 0.0927. Better shared calibration is worth more here than adding runs to a poorly calibrated campaign. Time-dependent bias or correlated channel errors would require a new calculation.

The native check uses `CondensationIsothermal`, an explicit tracer species map, ideal mass activity, a nonvolatile host and surface tension 0.03 N/m. The code supplies the kinetic path $3D_g/\bar v$ through the viscosity argument to the transport routine. This conversion sets the path length. It does not estimate air viscosity. Halving the step from 0.5 to 0.25 s changes each isotope score by less than 0.0002. We use the smaller score for power. The [replay tables](replay.md) also include alternative path conventions and finite-dose mass budgets.

## Ideal water uptake can mimic the signal near 60% humidity

The distinction depends on the solvent. The first test asks whether the effective $K$ can be at least 11 µg/m³. A second question is whether a tracer with **pure** concentration $C^0\ge11$ µg/m³ can dissolve ideally in the sample. Even dry samples can give different answers.

Use mole-fraction activity as in [Zhang et al., equation S2](https://doi.org/10.1021/acs.estlett.4c00608). Let $m_i=162.14$ g/mol for natural levoglucosan, $m_o$ be the number-average molar mass of the dry solvent, $m_w=18.01528$ g/mol for water and $w$ the mass of dissolved water per unit dry mass. The planar trace limit per unit dry mass is

$$
K_{\rm planar}=\frac{C^0\gamma}{m_i(1/m_o+w/m_w)} .
$$

Here $\gamma$ is the tracer's activity coefficient. The label has the same pure vapor pressure in this calculation. Its mass determines transport and the curvature correction. With ideal water in one liquid phase, water activity $a_w$ equals its mole fraction. Holding $\gamma$ fixed then multiplies dry $K$ by $1-a_w$. Ideal mass-fraction activity would give $1/(1+w)$ instead.

We used the two signal-weighted molar masses, 145.31 and 159.66 g/mol, as proxies. For $\gamma=1$, $C^0=13$ µg/m³ and 200 nm dry particles, effective $K$ reaches 4.79 and 5.25 µg/m³ near 60.3% and 60.4% relative humidity. That takes 0.187 and 0.171 g of water per gram of dry material. It increases diameter by 7.5% and 6.9%. Varying $C^0$ from 11 to 15 µg/m³ moves the matches to 53–66% humidity. We have no water measurements for the heated deposits.

![At 60% humidity, ideal water uptake gives a large positive signal. Growth from smoke measurements gives a much smaller signal. Allowing a higher capacity lowers power, even with many runs.](../../../images/xie-matrix/moisture.webp)

*Left, simulated particle minus gas signal for W1c. Humidity stays constant during each pulse. The vertical ranges use six growth estimates for separate Douglas fir smoke particles. Right, probability of rejecting an assumed capacity ceiling. Dots mark the solvent limits below. Dashed curves retain shared calibration error even with unlimited preparations.*

At 60% humidity the ideal calculation gives $S=0.203$ and 0.174, close to the dry low-$K$ predictions. Water need not have such a large effect. [Carrico et al. (2010), Figure 5](https://acp.copernicus.org/articles/10/5165/2010/) measured fresh smoke from other burns at about 90% humidity. Carbon-rich smoke had mean hygroscopicity $\kappa$ near 0.04. Six readings for dry Douglas fir fuel give about 0.014–0.045. We used those values in the growth relation $g^3=1+\kappa a_w/(1-a_w)$, with $g$ the wet-to-dry diameter ratio. At 60% humidity the W1c score then ranges from −0.036 to +0.030. Growth measurements would distinguish these scenarios.

We used additive volumes, organic and water densities of 1300 and 1000 kg/m³ and the Kelvin correction $\exp[2\sigma m/(\rho rRT)]$ for each species with molar mass in kg/mol. Water stays fixed during each pulse. Particula's `ActivityIdealMolar` and an independent adaptive integrator agree within 0.0004 in score at 0%, 50% and 60% humidity for $C^0=13$ µg/m³.

## Allowing for solvent composition lowers F11 power to 36%

For the dry experiment, target at most 5% relative humidity and check dew point. Measure the water and solvent inventory independently. Suppose $w\le0.007$, $m_o\ge145$ g/mol, $M\le11$ µg/m³ and $C^0\ge11$ µg/m³. If $\gamma\ge1$ and absorption is the only process, omitting curvature conservatively gives

$$
C\le c=\frac{11}{11}\,162.14\left(\frac{1}{145}+\frac{0.007}{18.01528}\right)=1.1812.
$$

Use $S_c=(1+c)\bar P-c\bar T$ with standard deviation $\sqrt{\big((1+c)^2+c^2\big)\big(s^2+0.05^2/n\big)}$. The combined systematic allowance of ±0.03 must be demonstrated again for these weights. At 16 preparations with 1% shared error the Gaussian cutoff is 0.0995. We applied it to the same 50 ng/m³ isotope simulations at 0.25 s resolution.

| Scenario | Mean particle | Mean gas | $S_c$ | Power at 16 | Power limit |
|---|---:|---:|---:|---:|---:|
| W1c | 0.44018 | 0.25056 | 0.14422 | 64.4% | 95.0% |
| F11 | 0.42179 | 0.25941 | 0.11537 | 36.1% | 68.5% |

*The means cover 20 minutes and use the injected dose as denominator. The last column removes independent run noise while keeping calibration error and adverse systematic shifts.*

**Why does F11 power fall from 86.7% to 36.1%?** Keep the same simulated particle and gas means. The first test gives $S=0.42179-0.25941=0.16238$. Allowing more uptake by the solvent gives $S_c=0.42179-1.1812\times0.25941\approx0.11537$. After the adverse 0.03 shift, the first mean is 0.13238, above its 0.0925 cutoff. The second is about 0.08537, below its 0.0995 cutoff. Random errors can still carry individual campaigns across either cutoff. The two powers answer different questions about the same simulated uptake.

At this precision, neither scenario reaches the 80% power target for the solvent test. Even halving the shared error only raises F11 power to 46.3% at 16 preparations. Keeping the 1% shared error and reducing the systematic bound to ±0.005 raises it to 81.7%. A positive result would still leave surface binding, chemistry and an incorrect solvent inventory to exclude.

## Sampling losses, a changing host or surface binding can mislead

1. **Missing vapor.** Begin both collections before injection. Co-inject a nonpartitioning gas tracer and characterize transport to both ports. At $M=K=11$ the simulated score is −0.0167. Missing the first 60 s gives +0.0116. Delaying the entire trace with leading zeros has a different effect. [Run the worked example](pulse.py).
2. **Mistaking material for absorbed vapor.** Check for particles and condensate in the injection line. Run blanks without a host, with an inert seed and with both channels measuring total tracer. Check denuder breakthrough, particle transmission, wall memory and recovery of intact label. Combine the biases. A 2% particle-channel gain alone adds about 0.012 at the boundary.
3. **Changing the host.** Measure size, mass, water content and temperature. In a simulation at $M=K=11$ with five-minute wall loss, slowing both exchange directions tenfold after two minutes raises the cumulative particle-to-gas ratio from 0.968 to 1.60. The instantaneous equilibrium ratio stays one. Changing mobility violates the fixed-operator assumption.
4. **Surface binding.** Reversible surface uptake can give the same linear signal as reduced bulk volatility at one diameter. At 200 nm a saturable surface with a 0.35 nm footprint radius and all sites available gives $S=0.183$ in one constructed rival. With 10% of the sites available the score drops to 0.080. Change diameter at fixed mass and repeat at lower dose to test area scaling and saturation. A positive test alone cannot identify an activity coefficient.

## Removing vapor works only if the two streams stay comparable

Split the same aerosol into two streams. Capture vapor in just one with a denuder and measure the amount $Q$. If the only difference is that extra gas sink, the untreated minus treated particle signal is the sum of the responses to each increment of removed vapor. For a stationary reversible system with one gas state, a gas pulse can put at most $M/(M+K)$ of its dose into particles. The gas return probability is its equilibrium fraction plus a sum of decaying terms with nonnegative weights. Common absorbing losses can only lower the particle response. Hence $\Delta P\le Q M/(M+K)$.

We split the [uniform particle dose](transport.md) after 15 minutes at 5 µg/m³ and modeled a two-second denuder that removes 99% of vapor in particle-free air. After another 15 minutes without wall loss, $\Delta P/Q$ is 0.511 and 0.188 for the two models. A ten-minute vapor wall lifetime reduces the first to 0.257, below the ceiling of one third for $M\le5.5$ and $K\ge11$.

[Denuder artifacts](https://doi.org/10.1080/02786826.2018.1546373) matter even with no wall loss. At $K=11$ the score $\Delta P-Q/3$ is −0.0143 of the starting particle dose. It rises to +0.0021 if both treated particles and collected vapor read 5% low. Losing 25% of the host mass in the treated stream alone gives +0.0042. Use a matching blank, swap the arms and measure particle size and mass in both. We would use this as a check on source partitioning. For the main experiment, first verify that both sampling ports see the full vapor pulse. Then measure dry host mass and water content before deciding which capacity ceiling can be tested.

[Return to the study](index.md) · [Compare other tracer choices](tracers.md)
