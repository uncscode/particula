# Settling can lower sea spray’s magnesium share by 3% over 10 km if faster-falling drops carry more magnesium

![After 10 km in a simulated 50 m mixed layer, magnesium’s share of airborne salt falls by 3.16% for drops enriched over a size interval and stays constant for uniform spray.](../../../images/wave-pool/toc.svg)

As sea spray settles out of a plume, does magnesium’s share of the airborne salt change downwind?
[Johnson and colleagues](https://doi.org/10.1029/2025JD045479) measured spray above a wave pool and proposed using its size distribution to predict coastal transport.
At 153.7 cm above the water, magnesium made up 5.36% of the dissolved solids on three collectors and 3.54% on one air filter.

We used Particula to calculate settling speeds and followed the spray for 10 km in a simulated 50 m mixed layer moving at 5 m/s.
When a band of faster-falling drops carried extra magnesium, **magnesium’s share fell by a median of 3.16% relative to its starting value**.
When the excess occurred only on the collectors, the airborne share stayed constant.
Both explanations fit the pool measurements.
Splash on the lowest collectors and a single filter at 153.7 cm left the composition of individual drop sizes uncertain.

## Magnesium’s apparent deposition speed was 1.51 times that of total dissolved solids

The researchers generated breaking waves in synthetic saltwater.
To estimate how fast each material left the plume, we divided its mean flux on the [three collectors](https://doi.org/10.17605/OSF.IO/649G2) by its airborne concentration in [Table 2 of the paper](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025JD045479).

**Measurements and apparent deposition speeds at 153.7 cm on the right side of the tower.**
The flux uncertainty is the sample standard deviation across collectors.

| Material | Airborne concentration (µg/m³) | Mean collector flux (mg/m²/day) | Apparent speed (cm/s) |
| --- | ---: | ---: | ---: |
| Total dissolved solids | 18.9 | 4.09 ± 0.55 | 0.250 |
| Magnesium | 0.67 | 0.219 ± 0.011 | 0.378 |

To recover the solids speed, convert 4.09 mg/m²/day to 4,090 µg/m²/day.
Dividing by 18.9 µg/m³ gives about 216 m/day.
Multiply by 100 cm/m and divide by 86,400 s/day to get 0.250 cm/s.

The speed ratio has a simpler check.
Divide magnesium’s share of the deposit (5.36%) by its share on the air filter (3.54%).
The result, about 1.51, measures how much richer the deposit was in magnesium.
It leaves open whether the excess arrived in fast-settling drops or came from another source on the plates.

Could the observed drop sizes explain the solids flux?
We applied Particula settling speeds to each day’s background-subtracted optical size distribution and scaled the total mass to the filter concentration.
The resulting fluxes of 2.50 and 2.63 mg/m²/day both fell short of the measured 4.09 mg/m²/day.
The optical sizer moved between positions and sampled this one for only about four hours during 1.39 days of active waves.

## Splash leaves room for different explanations of the same deposit

At 47 cm, the lowest collectors caught 47 times as much salt as those at 153.7 cm.
The authors suspected direct splash.
If splash supplied most of that salt, the lowest collectors tell us little about the composition of large airborne drops.

To test how splash affects the interpretation, we used Particula gas properties in a model of drops drying, mixing vertically, and settling.
We fitted collector fluxes at three heights, filter concentrations at 153.7 cm, and optical mass at 47 and 153.7 cm.
Each of 64 plume settings had three vertical mixing profiles.
All drop sizes shared one launch-height distribution.

**Cases that fit the pool measurements out of 192 per column.**
We allowed splash to reach only the lowest collectors.
The [fit criterion](methods.md) assumed 10% relative uncertainty in the filter’s magnesium fraction.

| Assumed source of excess magnesium | Without splash | With splash |
| --- | ---: | ---: |
| A residual on the collectors | 149 | 191 |
| Enrichment over a limited range of drop sizes | 138 | 192 |
| Enrichment above a size threshold | 0 | 192 |

Enrichment above a size threshold fit all 192 cases when we allowed splash and none when we excluded it.
The counts show which explanations can fit the data, but they cannot tell us which is most likely.

The authors corrected both filters and collectors for blanks.
A residual after that correction could reflect imperfect recovery or deposition outside wave periods.
It would affect the measured flux without changing the airborne mixture.

Could uniform spray fit without a collector residual?
In a [separate test with four optical size bands](methods.md), we assumed splash contained 3.51% magnesium.
Raising the assumed relative uncertainty in the filter’s magnesium fraction from 12.5% to 15% changed the number of passing cases from zero to 186 of 192.
At 15%, the fits typically attributed about 98% of the low deposit to splash.
Neither the splash share nor the uncertainty in the filter ratio was measured.

The result also depended on the simulation time step.
Of 72 cases we checked at 15% uncertainty, 70 initially passed and 43 still passed when we halved the time step without refitting.

## Magnesium’s share falls further in a shallower layer when faster drops carry more magnesium

For the downwind calculation, we used the four optical bands and allowed splash at 47 cm.
At 10% filter uncertainty, all 192 cases fit each of the three explanations in the splash comparison under these optical constraints.
We followed only the airborne spray at 153.7 cm, keeping its modeled settling speeds fixed and adding no fresh spray.

Over the same travel time, a shallower layer loses a larger fraction of its fast-settling drops.
That loss changes the composition of the remaining spray only if the drops differ in composition.

![At mixed-layer depths of 10, 50, and 200 m, the median magnesium share fell by 6.28%, 3.16%, and 1.01% relative to its initial value for enrichment over a limited size range. Uniform spray showed no change.](../../../images/wave-pool/transport.webp)

*Simulated change in magnesium’s share of airborne salt after 10 km at 5 m/s.*
The median and 10th–90th percentiles describe the spread across the 192 fitted cases for each model.
The pool experiment did not measure downwind composition.

In the 50 m layer, enrichment over a limited size range gave a relative decline of 2.63% to 3.45% in the middle 80% of cases.
Enriching all drops above a size threshold gave a similar median decline of 3.15%.

**Even when the share stayed constant, magnesium still left the air.**
Its median concentration fell by 0.060 µg/m³ with uniform spray, compared with 0.083 µg/m³ for enrichment over a limited size range.

We reran 72 of the fitted plume cases with new random trajectories and again with half the time step.
Without refitting, 54 cases with a collector residual and 57 with enrichment over a limited size range still matched the pool data in both checks.
The precise counts depend on numerical resolution, but both downwind outcomes remain possible.

## Size-separated filters could test whether the excess travels with the spray

Repeat the 153.7 cm measurement with separate filters for fine and coarse drops.
Use a radius of 5 µm at 80% relative humidity as the upper limit for the fine fraction.
Across enriched spectra that passed [both numerical checks](methods.md), magnesium’s mass fraction was a median of 0.46 percentage points higher in the coarse sample than in the fine sample.
Uniform spray predicts zero difference.
Some enriched spectra gave differences below 0.01 percentage point, so even a small measured difference would leave some enrichment possible.

Pair exposed and splash-shielded collectors at 47 cm and check how the shields affect aerosol collection.
Replicate the filters across independent wave runs.
A reproducible magnesium excess in faster-settling sizes would support carrying size-dependent composition into the [transport calculation](transport.py).
The difference between bulk deposition speeds alone cannot establish that change.
