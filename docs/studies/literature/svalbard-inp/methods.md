# How a freezing spectrum becomes a cloud prediction

The [Svalbard study](index.md) uses one filter’s freezing measurements to simulate ice formation in two layers of Arctic air. In the colder layer on 16 July, changing how we joined the readings reversed which fit produced more primary ice. In the warmer layer on 15 July, the fit with an explicit dust contribution produced fewer crystals than the direct fit under both rules. The layers exposed droplets to different parts of the freezing spectrum.

## Four curves agree at every sampled temperature

We reconstructed the cumulative number of ice nuclei per standard litre of air from filter II in [Tobo et al., Figure 2b](https://doi.org/10.1038/s41561-019-0314-x). The seven readings span −10 to −25 °C in steps of 2.5 °C. The direct fit joins those readings. The mixed fit first assigns as much of the −20 °C count as possible to six dust activity curves, then joins the remaining counts and adds the dust contribution back.

We tested the [Kawai et al. dust law](https://doi.org/10.1029/2022GL102470) and [five soil curves from Shi et al.](https://doi.org/10.5281/zenodo.19617227) at 192 logarithmically spaced diameters from 0.1 to 10 µm. We assumed spherical grains of density 2,650 kg/m³. A grain of mass $m$ grams with $s$ active sites per gram has freezing probability $1-\exp(-ms)$. A linear program chose nonnegative weights that left a nonnegative remainder at each temperature, with the remainder increasing or staying constant as the sample cooled.

With all seven readings held fixed, the tested curves could account for at most 0.02461 of 0.23763 L⁻¹ at −20 °C, or 10.36%. This limit depends on the reconstructed counts and the chosen dust curves. It cannot identify what was on the filter.

We joined adjacent values of the full count for the direct fit and of the remainder for the mixed fit. We drew straight lines either in concentration or in its logarithm. Where the remainder started at zero we used concentration for both rules. The four curves agree at the seven readings, but their slopes differ in between.

## The simulation derives freezing rates from a 1 K/min cooling ramp

We assumed laboratory cooling at 1 K/min. We set the number of susceptible droplets per standard litre of air, $M$, to twice the filter II count at −25 °C. For a cumulative count $N$, the cumulative freezing hazard is $H=-\ln(1-N/M)$. Each 0.01 K of cooling takes 0.6 s on that ramp. Dividing the increase in $H$ by 0.6 s gives a rate that reproduces the fitted spectrum on the ramp. The filter alone cannot establish that rate at constant temperature.

A curve can lie below another yet rise faster over part of the cooling ramp. For example, look up −16.00 and −16.75 °C in [`curves.csv`](data.md). With linear interpolation, the mixed count rises from 0.04499 to 0.06596 L⁻¹. The direct count rises from 0.04602 to 0.06618 L⁻¹. Over the same 45 seconds of cooling, the mixed fit adds about 0.02097 L⁻¹ and the direct fit adds 0.02016 L⁻¹. The mixed fit gains ground while remaining below the direct fit at both ends.

The calculation uses the change in hazard over each 0.01 K step. Each simulated droplet freezes when its accumulated hazard reaches a random threshold drawn from an exponential distribution of mean one. Droplets first wetted at entry start with zero exposure. For prior wetting, we include the exposure accumulated during cooling to the entry temperature. Droplets that freeze during this cooling count toward primary ice. Each surviving drop then accumulates exposure at the local rate while it remains liquid in the layer. The path through the layer determines how much time the droplet spends in intervals like the one above.

## Two soundings overlap the sampling window

[Maturilli and Kayser’s radiosondes](https://doi.org/10.1594/PANGAEA.875194) sampled two humid layers during filter II collection on 15–16 July 2016. Relative humidity reached at least 90% from 4,300 to 4,600 m on 15 July and from 4,650 to 4,800 m on 16 July. Temperatures there ranged from −13 to −11.2 °C and from −16.5 to −15.5 °C, respectively. Neither sounding establishes that the particles collected at Zeppelin Observatory reached those heights or that liquid cloud was present.

For the mixed and direct fits we supplied each level with 0.14 g of liquid water per kg of dry air. Evaporation cooled the air at fixed pressure until it reached saturation or exhausted the supply. We then held temperature and vapor fixed at each height. The simulation omits subsequent feedback from vapor depletion and latent heat release, as well as secondary ice formation.

We released droplets of 8 µm radius at the lowest humid level. The model boundaries lay 50 m above and below the humid layer. Vertical air speeds fluctuated around the prescribed ascent with a standard deviation of 0.35 m/s and a correlation time of 30 s. Particula supplied the population weights, air properties and settling speeds for ice spheres. For liquid drops we scaled those speeds by the liquid-to-ice density ratio. A custom CUDA calculation followed growth, evaporation, freezing and settling, conserving each drop’s water as it froze. We followed each path for up to 40 minutes, stopping when the particle left the layer, evaporated completely or sublimated completely.

## At 0.2 m/s on 16 July, interpolation also reversed the mass comparison

Each droplet contributes to the primary ice count when it first freezes, even if the crystal later disappears. It contributes to the exported mass only if it crosses the lower boundary as ice. At 0.8 m/s on 16 July the mixed fit exported slightly less mass under both interpolation rules. At 0.2 m/s the mass difference changed sign along with the count difference.

| July profile | Ascent (m/s) | Interpolation | Primary ice difference (L⁻¹) | Lower boundary mass difference (mg/m³) |
|---|---:|---|---:|---:|
| 15 | 0.8 | Log | −0.01121 ± 0.00001 | +0.00178 ± 0.00008 |
| 15 | 0.8 | Linear | −0.00875 ± 0.00002 | +0.00115 ± 0.00005 |
| 16 | 0.8 | Log | −0.00354 ± 0.00007 | −0.00032 ± 0.00009 |
| 16 | 0.8 | Linear | +0.00139 ± 0.00007 | −0.00032 ± 0.00008 |
| 16 | 0.2 | Log | −0.00814 ± 0.00021 | −0.01240 ± 0.00071 |
| 16 | 0.2 | Linear | +0.00387 ± 0.00019 | +0.01163 ± 0.00066 |

*Simulated mixed minus direct fit with prior wetting, per initial standard volume of air. Each ± gives one Monte Carlo standard error. We combined the two fits’ standard errors in quadrature using eight independent blocks per fit. These errors exclude uncertainty in the filter counts, freezing law and transport.*

## The refinement check covers the cold calibration

We compared the direct logarithmic fit with [Ren et al.’s calculation without bacteria](https://doi.org/10.5281/zenodo.24565596) (NoBac), scaled to the filter II count at −25 °C. We halved the time step from 0.125 to 0.0625 s and increased sampling resolution. Across 16 pairs, the largest changes in the differences were 0.000491 L⁻¹ for primary ice and 0.00099 mg/m³ for exported mass. The pairs span both days, ascent speeds and wetting histories at water supplies of 0.10 and 0.14 g/kg.

We reran all 48 pairs with [continuous sphere drag near Reynolds number one](https://github.com/uncscode/particula/pull/2497). The primary ice counts stayed the same in every pair. Settling after the first freezing event changed how much ice reached the lower boundary without reversing any of the mass comparisons.

For the comparison of mixed and direct fits we used 0.125 s steps and independent random seeds. We have no separate refinement test for the mixed fits, so the small differences in exported mass remain especially uncertain. The [data and replay guide](data.md) includes the full comparisons and simulation settings.
