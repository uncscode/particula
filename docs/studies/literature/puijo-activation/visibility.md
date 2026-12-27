# Changing cloud water moved visibility much more than changing the dry particles

The model made the Puijo cloud about twice as opaque as the tower record implied for most of 11 October. Changing the dry mixture moved the median optical range by only 3–4 m on the same path. Changing how much water condensed or evaporated moved the median by tens of metres. The size of this discrepancy led us to test water supply, particle abundance and the time available for growth.

[Main analysis](index.md) · [Fitting the particle mixtures](chemistry.md) · [Ascent and mixing](ascent.md)

## The tower constrains the area of the droplets

A shorter meteorological optical range means stronger extinction. We converted each minute’s range in metres to an extinction coefficient by dividing ln(20) by the range. The average was 0.02485 m⁻¹. For large water droplets the extinction cross section is approximately twice the projected area. If the 135 activated particles cm⁻³ from the inlet comparison account for that extinction, the number-weighted root-mean-square wet radius is about 5.4 µm. Droplets of different sizes can supply that same area with different amounts of liquid water. [Tower series](https://smear-backend.2.rahtiapp.fi/search/timeseries/csv?from=2014-10-11T20:25:00&to=2014-10-11T21:56:00&quality=ANY&aggregation=NONE&tablevariable=PUI_weather.Visibility1minAve) · [Väisänen et al., Table 1](https://doi.org/10.5194/acp-16-10385-2016)

The tower’s Vaisala FD12P converts near-infrared forward scattering at 875 nm to a calibrated range. We computed visible extinction at 550 nm with Particula’s Mie calculation for spheres. With the same simulated wet sizes, accounting for the nonabsorbing dry material’s refractive index changed extinction by less than 0.05%. Even assigning a strongly absorbing core changed it by less than 0.22%. Most of the modeled chemical response comes through the number and sizes of the droplets. [FD12P measurement principle](https://ghrc.nsstc.nasa.gov/pub/fieldCampaigns/gpmValidation/relatedProjects/c3vp/fd12p/doc/gpmvisecc3vp_dataset.pdf)

## Both mixtures produced too much extinction early and too little at the end

The two mixtures reproduce the same growth at 90% relative humidity. We passed each through the same 92 arrivals, first using hill-induced ascent with an assumed background lift of 0.15 m s⁻¹ and then using the hill contribution alone. Even the clearest simulated cloud had a median range barely half the observed 119.5 m. The paired ratios show why a single correction cannot explain the whole event.

| Ascent and soluble material | Median range | First 46 min, observed / model | Last 10 min, observed / model |
| --- | ---: | ---: | ---: |
| Hill plus background, sulfate-rich | 49.8 m | 2.51 | 0.71 |
| Hill plus background, glycol-rich | 54.0 m | 2.38 | 0.65 |
| Hill alone, sulfate-rich | 56.9 m | 2.21 | 0.73 |
| Hill alone, glycol-rich | 60.3 m | 2.09 | 0.69 |

*Ratios are geometric means of paired minutes with the original cloud-water inventory and cloud base assigned at tower arrival. The last two predictions reached 600–910 m as the assumed depth fell to 9 m. Puijo reported 107 and 127 m.*

The late reversal is particularly clear at 19:55 UTC (21:55 station time). In the [study archive](replay.md), the sulfate-rich reference in `gap/forward/baseline.csv` gives 719 m against 107 m measured. The simulated range was 6.7 times the measured range. Since extinction varies inversely with range, the modeled extinction was only about 15% of the observed value that minute.

The [cloud-base timing test](ascent.md) starts from a different calculation. With mixing already included, `ceiling-fit/frozen_clock.csv` gives 423 m for the arrival-time ceiling and 159 m for the closest-pass ceiling. Compare those last two values to isolate the effect of timing.

The measured range averaged 122.5 m with a temporal standard deviation of 16.5 m. The instrument’s ±10% accuracy allowance amounts to about 12 m at the median. That allowance describes calibration accuracy. The observed spread includes changes in the cloud, and the correlation between adjacent reports was 0.73.

We tested a common upward shift in the observed-to-modeled range ratio by resampling centered log residuals in 5-, 10-, 20- and 30-minute blocks. We allowed one calibration factor between 0.9 and 1.1 for the event. At a one-sided 5% false-positive threshold, the increase detectable with 80% power was 46–60% under the least favorable calibration. The actual geometric-mean excess was 70–101%. Independent simulations detected an injected doubling in at least 99.15% of 40,000 trials per design. This test assumes the blocks represent the fluctuations of this evolving cloud. Extrapolation to other clouds requires independent events.

## A small adjustment to retained water hid most of the chemical signal

For a controlled test, we created synthetic observations from the glycol-rich case with 40% of its simulated droplet water retained. Switching to sulfate at the same water fraction changed range by a median 10.0 m on the reference ascent. Allowing the sulfate case to retain 35.1% reduced the difference to 2.9 m. The left panel shows why adjusting water also helps early in the real cloud. At right, the error curves flatten as we allow water to vary.

![The model cloud starts too opaque. Changing retained water reduces the optical error across nearly all sulfate shares.](../../../images/puijo-activation/visibility_fit.webp)

*The bands span the two chemical endpoints. The right panel varies sulfate as a fraction of soluble dry volume. The four fitted water fractions refer to consecutive 23-minute windows. Station time is UTC+2.*

We scaled the water above dry cores for particles initially at least 1 µm in wet diameter, keeping their number fixed. Reverse-mode automatic differentiation through an interpolated grid of log optical range gave sensitivities to sulfate share and retained water. At 40% retained water the median range interpolation error on a withheld mixture was below 0.5%. Yet omitting just the final two minutes moved the best sulfate share from 40% to 11.25% on the reference path. The fit depends strongly on the assumed timing of cloud base.

## A shallow cloud captured the median but missed the droplet count

We next changed the physical inputs and repeated growth with a common water supply. For the sulfate-rich reference, we fitted one change at a time to the first 46 minutes. Compare the curves after the midpoint. A constant local depth sustained the cloud while the drier start left almost clear air as the off-site ceiling rose.

![Alternative first-half fits diverge late in the event. The constant-depth simulation stays close to the median while missing the observed fluctuations.](../../../images/puijo-activation/process_holdout.webp)

*The upper panel expands the cloudy range. The middle panel shows the full range on a logarithmic scale. The lower panel compares the assumed depths below the inlet. The clock follows the station archive, UTC+2.*

A direct replay at 34.6 m depth gave 117.5 m in the second half, the observed median. Its median absolute error of 9.1 m barely improved on carrying the first-half median forward (9.5 m). Its standard deviation was 1.5 m against 12.5 m measured. Over the full event it produced 214 activated particles cm⁻³ at arrival, far above 135. Lowering the initial humidity from 99% to 92.4% on the original paths instead gave a second-half median above 2 km.

Reducing particle abundance to 70% brought the arrival count to about 136 cm⁻³ while leaving range near 55 m. A joint fit of depth and particle supply favored about 45 m and 367 dry particles cm⁻³, well below the hourly inputs of 585–880 cm⁻³. Using the actual hourly spectra on the original paths changed the median from 49.8 to 49.4 m. The inlet counts limit how much of the optical discrepancy can be assigned to missing aerosol.

## Slower ascent can also match the bulk cloud

At the measured particle supply, a 40 m ascent lasting about 139 or 185 seconds in cloud gave median ranges of 124 and 128 m. With more time for condensation, the slower cooling lowered the mean peak supersaturation from 0.326% to 0.287%. The corresponding counts bracketed 135 cm⁻³. Both simulations activated every high-growth particle at the two selected sizes and none of the low-growth 150 nm particles. The observed fractions were 69%, 77% and 31%, respectively.

Light precipitation could remove some water early. The implied loss across the column was equivalent to 0.13–0.27 mm h⁻¹ in the first station hour and 0.18–0.35 in the next. The corresponding point rain rates were 0.25 and 0.027 mm h⁻¹. A point gauge cannot measure the change in precipitation flux through a moving layer. The late mismatch motivated a test of evaporation as drier air mixed into the cloud. [Cloud-base timing and mixing](ascent.md) · [Data and checks](replay.md)
