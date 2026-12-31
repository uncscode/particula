# How sea-salt particles enter the simulated cloud and collect water

The [Oʻahu comparison](index.md) asks how early a model needs to follow water uptake below cloud. The two wind cases use the same coastal dry sizes and humidity profile. Every cloud starts with the salt and water that reached 1,050 m in the corresponding calculation.

## Finite uptake limits wet size on the climb

For dry radius $d$ and fractional relative humidity $h$, we used the [Figure 4](https://doi.org/10.5281/zenodo.10052135) equilibrium radius $1.08d[1.1+1/(1-h)]^{1/3}$. This reproduces the archived radii to within 0.00001 µm. The 14.6 µm series has a column label suggesting 15.6 µm. Its values scale with 14.6 µm in all 1,022 rows. We used 14.6 µm for that check.

Once finite growth begins, we invert the radius relation to obtain the surface humidity. The difference between ambient and surface vapor pressure drives diffusion, with a [latent heat correction](../../../theory/dynamics/condensation-equations.md#condensation-with-latent-heat). Wet density comes from adding the volumes of dry salt and water at 2,160 and 1,000 kg/m³. The particle rises at air velocity minus its settling speed. We used Particula’s sphere drag and mass transfer in the steady reference and Particula’s transport coefficients in a custom CUDA integrator for the ensembles.

We initialized each core at equilibrium at 10 m. The wind adds a Gaussian fluctuation with a standard deviation of 0.30 m/s and a 60 s correlation time to each prescribed mean. We held each draw for one second and used steps of at most 0.5 s, shortening steps at the switch and profile boundaries. The model follows descending cores too, stopping at the ground, the first arrival at 1,050 m or the time limit. After a core switches to finite uptake it retains that treatment even if it descends. The final 29 m extend the archived temperature and pressure gradients and take humidity linearly to saturation.

For each of the two winds we ran 8,192 histories × 50 dry radii × three growth starts. The [input notes](reproduce.md) explain the sampling and weights. Pooling the first arrivals makes all drops start their cloud calculation together. This removes any real spread in arrival times.

## Each super-droplet represents a group with the same salt and water content

At each dry radius we sorted the arriving drops by wet radius, split them into four equal-frequency groups and split again at 40 and 50 µm. A representative holds the mean wet volume of its group. We checked that this preserved number, salt, liquid and counts above both thresholds. A normalization volume of 8,192 × 12 × 1,000 m³ makes the represented counts integers. It cancels from concentrations and gives no estimate of plume dimensions.

We added 512 equal-number groups of pure water drops with a lognormal radius distribution, median 6 µm and geometric standard deviation 1.12. At 50 drops/cm³ these supply 0.048 g/m³ of liquid. We prescribed this already activated population because the slides cannot constrain the small particles that formed it.

The 200 m deep layer starts at 290.72 K and 901.41 hPa. The interactive calculations start at saturation. Pressure falls hydrostatically as the air rises and cools. Condensation takes water from the common vapor reservoir and heats the air. We update volume using dry air mass, temperature, pressure and vapor mixing ratio, while keeping latent heat and transport coefficients at entry values. We neglect curvature and ventilation. Cloud gusts have a standard deviation of 0.15 m/s and a 40 s correlation time. Mixing adds particle-free air at 99% relative humidity and the layer temperature, increasing dry air mass at a fractional rate of 0.0008 per metre of positive ascent.

## Collection changed the amount of water more than the uptake start did

The [gravitational collection kernel](../../../theory/clouds/droplet-spectra-warm-rain.md#theory-6.2.3-p3) multiplies the swept cross section by the difference in fall speeds and an assumed collection efficiency. For larger and smaller radii $R$ and $r$ in micrometres, efficiency is one at $R \geq 50$. Below that size we use $0.00045R^2(1-3/r)$ clipped to the range zero to one. We also halved this assumed efficiency to test how much the choice mattered.

**Liquid in drops of wet radius ≥50 µm after 15 minutes with uptake from release**, in mg per initial m³ including exports. Each row adds the indicated process to the preceding calculation except the last, which halves efficiency in the mixed case.

| Cloud calculation | 0.22 m/s below cloud | 0.40 m/s below cloud |
| --- | ---: | ---: |
| Maintain 0.1% supersaturation without collisions | 0.022 | 0.030 |
| Let droplets share vapor and heat the air | 0.022 | 0.031 |
| Add gravitational collection | 0.864 | 1.055 |
| Add gusts | 0.924 | 1.127 |
| Add entrainment | 0.753 | 0.920 |
| Halve collection efficiency | 0.212 | 0.265 |

In the stronger wind case the 29 m shortcut advanced the count threshold by 66 seconds even in the shared-vapor calculation without collisions, gusts or entrainment. The initial size difference alone could produce an earlier crossing. Background-only runs produced no drizzle in 15 minutes. That result depends on the narrow background distribution and the number of simulated drops.

**How the threshold changes the time advantage.** These are mean seconds from cloud entry in the 32 paired mixed clouds. Both thresholds include exports and refer to drops of at least 50 µm wet radius per initial m³.

| Wind below cloud | Threshold | From release | Last 29 m | Seconds earlier |
| --- | --- | ---: | ---: | ---: |
| 0.22 m/s | One drop | 144.8 | 112.3 | 32.5 |
| 0.22 m/s | 0.01 mg liquid | 379.3 | 368.0 | 11.3 |
| 0.40 m/s | One drop | 105.9 | 49.9 | 56.0 |
| 0.40 m/s | 0.01 mg liquid | 344.4 | 322.1 | 22.3 |

## The result survived changes in how drops met

We used the single-collection form of the [super-droplet method](https://doi.org/10.1002/qj.441). For $N$ randomly paired positions, the probability for a selected pair is the kernel times the larger represented count times the step duration divided by volume, multiplied by $N(N-1)/(2\lfloor N/2\rfloor)$. A successful collision merges the smaller count of pairs, conserving salt and water separately. When counts are equal, the products split between the two positions.

The fixed-position calculation includes empty positions in the matching and probability factor. Empty pairs do nothing. It uses the same pair draws and random numbers for each uptake start. The native Particula calculation pairs occupied positions only, in separate boxes. The same seed preserves the gusts while collision partners may diverge. In a check with identical pairs, both implementations reproduced member losses and both masses exactly across 24 trials with 34 accepted events.

**Mean seconds earlier with the final 29 m compared with uptake from release.** Each comparison uses 16 paired cloud seeds per wind except the fixed baseline (32) and the two removal tests (eight). Values are rounded to whole seconds.

| Mixed cloud | 0.22 m/s | 0.40 m/s |
| --- | ---: | ---: |
| Fixed positions, 0.5 s step, 812 positions | 33 | 56 |
| Native active positions | 31 | 56 |
| Halve the step to 0.25 s | 33 | 58 |
| Increase to 1,524 positions | 33 | 56 |
| Both refinements | 34 | 55 |
| Keep only cores arriving under both treatments | 37 | 60 |
| Reduce salt supply tenfold | 13 | 26 |
| 25 background drops/cm³ | 30 | 54 |
| 100 background drops/cm³ at a 0.25 s step | 32 | 58 |
| Remove collectors at 70 µm at a 0.125 s step | 32 | 58 |
| Remove collectors at 100 µm at a 0.125 s step | 32 | 58 |

The native timing advances were 31.47 and 56.13 seconds before rounding. The corresponding 95% intervals were 29.0–33.8 and 54.3–58.0 seconds. Beginning 200 m below cloud base instead changed native mean times by only 0.06 and 0.13 seconds in magnitude. Those differences average over crossings measured in 0.5 s increments.

## The accounting separates removal by size from settling

Each step updates the air and condensation, removes a well-mixed fraction $1-\exp(-v\,\Delta t/200)$ by settling at speed $v$ in m/s, then processes collisions. We round settling losses to whole drops. Drops reaching 70 µm leave before or after collisions through a separate size cutoff. We count each exit once and stop growing that drop. Raising the cutoff to 100 µm increased the two reference totals from 0.724 to 0.806 and 0.878 to 0.984 mg per initial m³ at the shorter step.

**Liquid mass in drops of at least 50 µm wet radius at 15 minutes**, in mg per initial m³ in the fixed-position mixed clouds. The last two contributions accumulate over time. Rounding can affect the sum.

| Wind and uptake start | Suspended | Crossed the moving bottom | Removed at 70 µm | Total |
| --- | ---: | ---: | ---: | ---: |
| 0.22 m/s, release | 0.4201 | 0.1273 | 0.2054 | 0.7527 |
| 0.22 m/s, last 29 m | 0.4206 | 0.1287 | 0.2082 | 0.7576 |
| 0.40 m/s, release | 0.5132 | 0.1559 | 0.2511 | 0.9203 |
| 0.40 m/s, last 29 m | 0.5112 | 0.1593 | 0.2604 | 0.9309 |

With fixed positions and the stronger wind, the shortcut increased the mean total even though slightly less water remained aloft. Subtract the release row from the last 29 m row at 0.40 m/s. The two exits together gained about 0.0127 mg per initial m³, while the suspended amount fell by 0.0020 mg per initial m³. The net gain of about 0.011 mg per initial m³ depends on counting the exported water. For a probe sampling the layer at 15 minutes, divide the suspended mass by the cloud volume at that time. The [active-only sampler](index.md) leaves the sign of the total change uncertain.

Over 2,160 trajectories including 96 native runs, the largest relative salt and total water errors were 3.71 × 10⁻¹⁵ and 1.53 × 10⁻¹⁴. Vapor dominates the total water denominator. The largest sampled collision probability was below 0.358. The model checks represented counts against mergers and exits every minute.

We drew 10,000 bootstrap samples of whole paired cloud seeds. In each draw we divided the difference of means by the corresponding mean for uptake from release to estimate the relative mass change. The intervals cover cloud sampling alone. They omit uncertainties in the observations, subcloud weather, assumed background, dilution and collection law. The [downloadable calculation](onset.py) reproduces the intervals directly from individual runs.
