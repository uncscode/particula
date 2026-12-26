# How the Helmos measurements constrain the missing nuclei

The [Mount Helmos comparison](index.md) asks whether returning one nucleus for every retrieved droplet would bring the counter’s activation midpoint down to the predicted cloud peak. We first matched the instruments in time, then calculated the smallest number of nuclei that could close the gap. We used Particula to ask how different the cloud peaks could be for similar counter midpoints.

## Six windows link the probe and counter to the same cloud interval

[Foskinis et al.](https://acp.copernicus.org/articles/24/9827/2024/#section2) measured droplet properties with a PVM-100 optical probe. At the same station, a mobility particle sizer and a CCN-100 cloud condensation nuclei counter sampled aerosol through a PM₁₀ inlet. Individual drops small enough to enter could dry and leave their nuclei among the sampled particles. The authors used an effective droplet diameter above 13.5 µm to identify intervals when the sampled aerosol was likely to consist mainly of particles between droplets. That diameter describes the population, so some smaller droplets could still get through.

We joined [EnviDat 537](https://doi.org/10.16904/envidat.537) Figures 6 and 7 on exact UTC timestamps. Figure 6 supplies the retrieved and modeled droplet counts. Figure 7 supplies the fitted midpoint and modeled peak. We used the authors’ published model outputs directly.

**Selection of the six intervals for the inlet test.** Each row retains a subset of the row above.

| Selection | Windows remaining |
|---|---:|
| Timestamps common to both figures | 163 |
| All paired fields present | 75 |
| Probe estimate and both droplet predictions at most 400/cm³ | 65 |
| Equivalent black carbon below 0.01 µg/m³ | 16 |
| Nearest hourly reading within 30 minutes, air above 0 °C and 90% of effective diameter above 13.5 µm | 12 |
| All 12 six-minute counter entries available, mean midpoint matches Figure 7 and every probe effective diameter exceeds 13.5 µm | 7 |
| Probe estimate within 25% of the lower-station prediction | 6 |

The [supplementary figures](https://acp.copernicus.org/articles/24/9827/2024/acp-24-9827-2024-supplement.pdf) let us reconstruct the probe clock. Figure S3 contains untimed droplet counts and radii. Figure S4 supplies times and the same radii. We accepted only unique, equal radii in matching runs of three or more within each air-mass class. This gave 388 matches in the free-tropospheric worksheet and 791 in the boundary-layer worksheet.

For each of the 12 warm windows, averaging the next 72 minutes of probe counts starting at the Figure 6 timestamp recovered the archived count to within 0.000002/cm³. Centering the window instead gave a median absolute difference of 4.91/cm³. The Figure 4d interstitial midpoints averaged over the forward window reproduced Figure 7 within 0.000001 percentage points in nine windows. Seven also passed the completeness and diameter tests above.

Each of the final six windows contains two fits, each recorded six times. Those repetitions determine time weights. Five windows fall on the morning of 22 November 2021 and one on 23 November. Adjacent windows share fits, so six windows represent only two episodes. The temperature and black carbon screens alone cannot establish the origin of the air or rule out ice aloft.

## Each missing nucleus increases both the active count and the total

For each Figure 4d fit, we evaluated the [sigmoid used by Cerully et al.](https://doi.org/10.5194/acp-11-12369-2011) at supersaturation *s* in percent. The archived parameters give the fitted upper limit $E_j$ in cm⁻³, midpoint $s_j^*$ in percent and negative slope parameter $C_j$ for fit $j$.

$$
F_j(s) = \frac{E_j}{1+(s/s^*_j)^{C_j}}.
$$

Let *F* be the mean of these fitted curves, *E* the mean of their upper limits and *p* the published model peak. If all *X* missing nuclei per cm³ activate by *p*, the restored fraction is

$$
\frac{F(p)+X}{E+X}.
$$

For this fraction to reach one half, the minimum addition is the larger of zero and *E* − 2*F*(*p*). Subtract the probe estimate *D* to obtain the shortfall under the one-nucleus-per-drop assumption. The [worked example](bound.py) repeats the calculation for all six windows.

This is a lower bound. More nuclei would be needed if some activated only at higher supersaturation. Coalescence can collect multiple nuclei in one drop. Evaporation, scavenging and changes in air mass can also break the link between missing nuclei and observed drops.

## The counter uses the volume of its sample flow

The [CCN-100 Operator Manual, DOC-0086 Rev I-2 (2012), Appendix A, pp. 102–103](https://d3pcsg2wjq9izr.cloudfront.net/files/43294/download/649846/1-3.pdf#page=102) from Droplet Measurement Technologies (DMT) gives the native concentration as 60 times the sum of qualifying bin counts and overflow counts per second, divided by the volumetric aerosol sample flow in cm³/min. The denominator excludes sheath air. DMT [calibrates the sample flow at the inlet with a volumetric displacement meter, §8.2.2, pp. 40–43](https://d3pcsg2wjq9izr.cloudfront.net/files/43294/download/649846/1-3.pdf#page=40). The instrument equation includes no conversion to standard temperature and pressure.

[Foskinis et al., §2.3.6](https://acp.copernicus.org/articles/24/9827/2024/#section2) describe optical counting and six-minute steps. The archive explicitly identifies the Figure 2 aerosol totals as ambient. For Figure 4d, it gives *E* in cm⁻³ without a reference temperature or pressure. The fits alone cannot tell us whether the team rescaled the readings before fitting.

Changing the reference volume rescales all the counter concentrations together. The fitted midpoint stays fixed because both the response and its upper limit scale by the same factor. The shortfall changes because we keep the probe estimate *D* fixed in nuclei per cm³ of outdoor air, assuming one nucleus per drop.

At 05:29 the unscaled counter curve requires 151.05 extra nuclei/cm³. After multiplying the curve by *k*, the requirement is *k* × 151.05. To make the probe’s 81.36 drops/cm³ just sufficient at one nucleus per drop, *k* would have to be 81.36 / 151.05 ≈ 0.539. The hypothetical standard-air conversion below gives a larger multiplier, so the counter would still require about 112.5 nuclei/cm³.

**Even a hypothetical conversion from standard air leaves a shortfall at 05:29.** We used the nearest hourly summit record, 760 hPa and 275.028 K at 05:00 UTC, for this test.

| Assumed basis of fitted concentrations | Multiplier | Shortfall (cm⁻³) |
|---|---:|---:|
| Directly comparable to outdoor air | 1 | 69.69 |
| Standard air at 1013.25 hPa and 273.15 K | (760 / 1013.25) × (273.15 / 275.028) ≈ 0.745 | 31.16 |

The other [sensitivity tests](index.md#the-assumed-air-volume-and-upper-count-can-change-the-answer) change the reference population by using *F*(1%) in place of *E*, then increase *D* by 15.8%. To check whether the researchers applied a conversion, compare the fit inputs with counts reconstructed from the raw scans and sample flow. The processing records and the sample temperature and pressure could explain any difference.

## Similar fitted midpoints can hide different sampled populations

We used the summit size distribution as a starting point for each parcel. We treated hourly weather and mobility measurements as constant over the hour starting at each timestamp. We weighted each hour by its overlap with the 72-minute interval. The 40 dry diameter bins in Figure 5 span 10–800 nm. Their sums reproduce the ambient summit totals. We set small negative bin counts to zero and rescaled the positive bins to preserve each original total.

To represent the missing nuclei, we added a hypothetical population to the summit distribution. We also ran controls using the summit distribution alone. Across the 12 warm windows, we screened 6,300 steady ascents for further study. We compared simulated droplet number and effective radius with the probe estimates, allowing differences of 15.8% and 10%, respectively. We also required the sum of absolute errors in sampled bin counts to stay within 20% of measured total number and the sampled half-number point to fall within 0.10 percentage points of the archived midpoint. Of the 6,300 cases, 359 met all four conditions. The summit spectrum helped construct and select the cases, so passing these tests supplies no independent estimate of their probability.

In the four reconstructions shown in the [main comparison](index.md), [Particula’s parcel solver](https://particula.science/guide/processes/parcels/) integrated water uptake and cooling for one kilogram of dry air using adaptive ROS3 on CUDA. We initialized temperature and pressure from summit conditions and relative humidity at 99%. Each added mode was lognormal with geometric standard deviation 1.30. All particles had κ = 0.27. We tracked the same dry nuclei through growth and expansion, with no entrainment, collisions or ice.

We divided a half-normal distribution of rising speeds into equal-probability intervals and used the speed at the midpoint of each interval’s probability range. All paths rise the same distance, so faster paths take less time. We averaged each path’s own peak. We counted drops with final wet diameter at least 3 µm and passed particles smaller than 10 µm through the simulated inlet. Their dry diameters determine activation in an equilibrium κ-Köhler counter at the archived activation temperature and surface tension of 0.072 N/m.

**The denominator changes the midpoint.** For the 05:29 cases after 180 m of ascent, the screening test interpolates to half of all particles passing the inlet. The reported fitted midpoint instead uses half the upper limit fitted to the ten simulated settings from 0.1% to 1%.

| Quantity | 115 nm addition | 180 nm addition |
|---|---:|---:|
| Sampled half-number point | 0.796% | 0.713% |
| Fitted activation midpoint | 0.729% | 0.693% |
| Pooled effective radius | 9.60 µm | 9.11 µm |
| Mean of individual radii | 9.95 µm | 9.27 µm |

For the 180 m cases and the 21-speed tests at 155 m, we fitted the upper limit, midpoint and slope together. We allowed midpoints from 0.01% to 2% and slope magnitudes from 0.2 to 40. We capped the upper limit at three times the last count. The finer 33-speed check at 155 m used an independent, unconstrained least-squares fit. A curve still rising at 1% can leave the upper limit poorly constrained.

We pooled effective radius in two ways. At 155 m we took half the ratio of the summed third and second moments of wet diameter for droplets at least 3 µm across. At 180 m we used liquid water as a volume proxy. If a path has liquid water content *L* and effective radius *r*, we divide the sum of *L* by the sum of *L*/*r* across paths. Averaging the radii directly gives each path equal weight.

## Slower ascent and more particles have opposite effects on droplet number

For 05:29, we combined two dry mode centers, two added concentrations and two updraft distributions at a fixed ascent of 155 m. Each of the eight combinations used 21 speeds and 344 size classes. To isolate each change, we averaged the four paired differences that held the other two inputs fixed.

**All three changes lowered the mean peak, but only slower ascent reduced droplet number.**

| Change | Mean peak change (percentage points) | Droplet change (cm⁻³) |
|---|---:|---:|
| Increase dry mode center from 115 to 180 nm | −0.035 | +4.1 |
| Increase added number from 40.68 to 81.36/cm³ | −0.053 | +25.8 |
| Reduce half-normal scale from 0.635 to 0.302 m/s | −0.121 | −21.9 |

## The smaller response difference survives refinement

At 04:17, both cases started with 265.75 particles/cm³, including 47.69 added to the observed 218.06/cm³. The updraft scale was 0.577 m/s. Increasing dry mode diameter at fixed number also increased dry volume. Within each case, subdividing the 38 interior bins preserved both number and dry volume.

We raised the entire entering concentration by 10% at fixed sizes, then separately increased each updraft speed by 10%. The table subtracts the gain from faster ascent from the gain from more particles. A negative value favors faster ascent. All four rows use 155 m of ascent, including the shorter version of the 05:29 comparison.

**The ordering holds across the two grids, though the smaller advantage at 04:17 falls from 0.69 to 0.44 drops/cm³.**

| Start and added diameter | 21 speeds, 344 classes (cm⁻³) | 33 speeds, 534 classes (cm⁻³) | Fine-grid mean peak |
|---|---:|---:|---:|
| 04:17, 75 nm | −0.69 | −0.44 | 0.505% |
| 04:17, 180 nm | +1.08 | +1.13 | 0.424% |
| 05:29, 115 nm | +0.85 | +1.01 | 0.471% |
| 05:29, 180 nm | +5.06 | +4.99 | 0.263% |

For this 155 m comparison, the finer grid also doubled the number of output steps from 180 to 360 and tightened the solver’s relative tolerance from 0.000002 to 0.000001. This test covers the selected examples. It cannot establish how often either response occurs in the observed clouds.

[Return to the Helmos study](index.md) · [Data and reproduction instructions](data.md)
