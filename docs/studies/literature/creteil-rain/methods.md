# How drop size and evaporation limit particle and gas collection

The [Créteil comparison](index.md) uses sodium to set a 15.97% ceiling on the share of chlorine that particles with the pre-rain composition could supply. How close can falling drops get to that ceiling? At an assumed first-bottle depth of 0.08 mm, the smallest available drops could deliver 14.4% of the chlorine in continuously fresh air. That share depends on how much air the drops sweep through and what fraction of the particles hit them.

## The reported washout ratio implies more chlorine than the column holds

[Audoux et al., equations 2–3](https://doi.org/10.5194/acp-23-13485-2023) and [supplementary Table S6](https://doi.org/10.5194/acp-23-13485-2023-supplement) compare the concentration of an element per kilogram of rain with its concentration per kilogram of air. The rain concentration divided by the air concentration gives the washout ratio $W$. Rain of depth $P$ mm deposits $P$ kg of water per square metre. At uniform air density $\rho_a$, the height of air containing that much of the element is $WP/\rho_a$ metres. This calculation assumes that the airborne concentration at the surface represents the whole column.

Of the three storms with paired measurements, only the March storm (R3) requires more than 2 km of air for chlorine. We used the same first-bottle depth range and air density of 1.20 kg/m³ for all three storms. The last column assigns all the rain sodium to particles with each storm’s pre-rain composition.

| Storm | Air needed for Cl at 0.06–0.10 mm | Air needed for Na | Maximum Cl share from those particles |
| --- | ---: | ---: | ---: |
| R2 | 153–255 m | 81–135 m | 53.1% |
| R3 | 3,481–5,802 m | 556–927 m | 16.0% |
| R8 | 720–1,200 m | 150–250 m | 20.8% |

The [budget example](budget.py) shows why the last column is $W_{\rm Na}/W_{\rm Cl}$. Water depth cancels. The limit applies to the composition of the material collected, even when wind replaces the air. If the particles carrying chlorine reach drops more readily than the particles carrying sodium, the captured mixture can differ from the filter.

## Matching the plotted coefficient leaves the source of chlorine open

We reproduced the R3 chlorine scavenging coefficient to within 0.03%. The point in [Figure 6](https://acp.copernicus.org/articles/23/13485/2023/acp-23-13485-2023-f06-web.png) reads 1.09042 × 10⁻⁵ s⁻¹. We converted the initial rain rate of 1.128 mm/h to metres per second, multiplied by the washout ratio of 69,618 and divided by the 2,000 m cloud height. The result was 1.09068 × 10⁻⁵ s⁻¹. The plot and the washout ratio share the same rain observations.

Using the plotted coefficient directly as a particle loss rate would supply just 0.12% of the bottle’s chlorine. The washout ratio compares concentrations per kilogram, whereas the rain rate gives water volume per unit area per second and the column height gives air volume per unit area. To express the observed chlorine flux per unit of chlorine initially in the column, multiply the reconstructed coefficient by the water-to-air density ratio, 1,000/1.20.

Even that larger initial rate cannot sustain the observed flux as the column empties. For a constant fractional loss rate $k$, the share removed during time $t$ is $1-\exp(-kt)$. At the initial rain rate, collecting 0.08 mm takes about 255 s.

| Hypothetical isolated column over 255 s | Rate (s⁻¹) | Initial stock removed | Bottle chlorine supplied |
| --- | ---: | ---: | ---: |
| Use the plotted value directly | 0.0000109 | 0.28% | 0.12% |
| Use the initial flux per unit stock | 0.00909 | 90.2% | 38.9% |
| Collect every particle | — | 100% | 43.1% |

The two percentage columns use different inventories. At 0.08 mm, the [air column holds 40.11 µg Cl/m² and the bottle holds 93.08 µg Cl/m²](index.md). Removing 90.2% of that airborne stock delivers about 36.2 µg Cl/m², or 38.9% of the bottle total.

That much chlorine in particles of the measured composition would bring too much sodium. Even assigning all the bottle’s sodium to those particles allows only 14.87 µg Cl/m². The last two rows therefore illustrate what the column could supply if we tracked chlorine alone. The authors’ original calculation files were unavailable.

## Evaporation gives small drops more collecting area aloft

Suppose a drop of fixed diameter $D$ collects every point particle in its path. The Particula sedimentation kernel gives a swept volume per second of $\pi D^2 v/4$ at relative speed $v$. For a fall distance $H$, multiply by the fall time $H/v$ and by $6P/(\pi D^3)$ drops per square metre, now using metres for both $P$ and $D$. The equivalent depth swept is $1.5HP/D$. For 0.08 mm of rain falling 2 km in drops 0.30 mm across, this gives 800 m. [Equation 6.4.3.1](../../../theory/clouds/cloud-processing-wet-deposition.md#theory-6.4.3-eq1) accounts for paths that overlap in still air.

The rain counter measures drops at the ground. To calculate their earlier sizes we integrated back up through the [Trappes sounding](data.md) using spherical drag and a [ventilated evaporation model](https://ntrs.nasa.gov/api/citations/19820022556/downloads/19820022556.pdf#page=161). The smaller the drop, the greater the fraction of its original water lost on the way down.

| Ground diameter | Reconstructed diameter at 2 km | Descent | Initial water per unit collected |
| --- | ---: | ---: | ---: |
| 0.3125 mm | 0.593 mm | 934 s | 6.85 |
| 0.5625 mm | 0.742 mm | 698 s | 2.29 |
| 0.9375 mm | 1.049 mm | 490 s | 1.40 |

We used Particula’s fall speeds, air viscosity, thermal conductivity, and Buck vapor pressure. The change in squared diameter during descent follows $dD^2/dt=-8G(1-\mathrm{RH})f$, where $1/G$ sums the vapor diffusion and thermal resistances and RH is a fraction. For $X=\mathrm{Sc}^{1/3}\mathrm{Re}^{1/2}$, ventilation $f$ is $1+0.108X^2$ below 1.4 and $0.78+0.308X$ otherwise. The Schmidt number uses the diffusivity of the species being transferred. We treated the drops as liquid throughout. We followed only drops that reached the ground, with no merging or breakup.

## Deflection keeps some airborne particles out of the drops

We deliberately chose particles that are easy to collect. Each salt particle has a dry diameter of 6.8 µm, density of 2,160 kg/m³, and hygroscopicity κ of 1.1. Its approximate dry aerodynamic diameter is 10 µm. That choice puts all the measured elemental mass near the inlet cutoff. The filter did not measure this size distribution.

Particula gives particle water uptake at the local humidity, capped at 99.5%. A study-specific Warp calculation follows particles in potential flow around a spherical drop. It includes inertia, slip-corrected nonlinear drag, gravity, and random displacements from Brownian diffusion. Every contact sticks. We sampled impact distances in units of drop radius as $1.35u^2$ for stratified uniform $u$ between zero and one, with area weights $4(1.35)^2u^3$. Particles start eight radii upstream. We correct the incident flux for their settling velocity.

For each combination of 80 ground diameters and 16 heights, we ran two independent sets of 16,384 trajectories. All paths reached an exit or contact. None hit from the outermost 3% of the sampled $u$ range. With the smallest drops first and uniform counts within each diameter class, both runs predict that particles supply 14.38% of the bottle’s chlorine. This agreement measures numerical repeatability. It leaves the actual particle sizes and airflow uncertain.

## The same drop population must collect both elements

To calculate the most favorable mixture, we spread the counts uniformly within each of 16 measured diameter classes using five Gauss–Legendre points. We let the [digitized counts](data.md) vary by 50 in either direction per occupied cell, with at least one drop. We then allocated 0.08 mm of water to the smallest available sizes while reserving enough drops to reach the storm total of 1.03 mm.

Requiring a common release schedule for every size lowers the upper limit from 14.4% to 5.9% of the chlorine. If the collector misses no early rain, a slow class cannot have delivered a greater fraction of its eventual water than a fast one. In this column, both particle capture and gas uptake per unit water decrease with drop size. The first bottle therefore cannot collect more per kilogram than the storm as a whole. We used the storm mixture with the most small drops allowed by the counts to set this limit. A finite burst may deliver less. The [moving shower test](timing.md) relaxes the timing assumption.

For each mixture we also calculated how much gaseous hydrogen chloride (HCl) would supply all the remaining chlorine. We used the [Tang et al. diffusion product](https://doi.org/10.5194/acp-14-9233-2014) of 118 Torr cm²/s near 296 K, scaled diffusivity with temperature to the power 1.75 and inversely with pressure, and integrated $2\pi D f$ times diffusivity along each trajectory. This gives air volume cleared of gas if the surface absorbs every molecule that reaches it. Only the chlorine mass counts. We assumed uniform gas mixing ratio and no release back to the air.

Shifting counts toward either edge of a diameter class changes the required HCl mixing ratio by tens of parts per trillion by volume (pptv). Changing the arrival order shifts it by hundreds. Each row uses the same distribution within each class for the bottle and the storm.

| Within-class count density | Small drops first (pptv HCl) | Common schedule, favorable limit (pptv HCl) |
| --- | ---: | ---: |
| Linear toward smaller drops | 260 | 1,023 |
| Uniform | 273 | 1,045 |
| Linear toward larger drops | 286 | 1,074 |

## Depleting the air raises the gas requirement by about 26 pptv

Isolating the air and allowing it to cool and moisten reduced the sodium contribution from 90.0% to 74.7% and raised the HCl requirement from 273 to 299 pptv. Both cases use the same small-drop mixture.

Drops crossing the same layer can encounter air that earlier drops have cooled, moistened, or depleted of particles and gas. For an exposure $x$ equal to swept volume divided by layer volume, the drops remove $1-\exp(-x)$ of the remaining stock. Between crossings the deficit decays exponentially with the stated air replacement time. We treated the water deficit similarly, accounting for latent cooling through a linearized saturation vapor density.

| Air available to the small-drop mixture | Sodium supplied | HCl needed | Water at cloud base for 0.08 mm at ground |
| --- | ---: | ---: | ---: |
| Continuously fresh | 90.0% | 273 pptv | 0.209 mm |
| Replacement time of 300 s | 78.7% | 291 pptv | 0.202 mm |
| Isolated, fixed humidity | 76.2% | 295 pptv | 0.209 mm |
| Isolated, cooling and moistening | 74.7% | 299 pptv | 0.199 mm |

The layer calculation updates drop size and residence time while retaining the original collision efficiencies. It checks water conservation and the balance between air replacement, final depletion, and capture. Even in fresh air, this mixture falls short of the measured sodium. The missing chlorine could also have arrived in cloud water or on particles of different composition.

[Reproduce the calculations](data.md)
