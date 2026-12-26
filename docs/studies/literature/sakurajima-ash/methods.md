# The measured fine ash supplied too little mass for the observed fall speeds

## A single coarse-bin count set the full-flight peak

The strongest pulse in event A came about a minute before the aircraft tape opened. Using the upper edge of each size bin gave a peak of 6.115 mg/m³ at 14:47:58 JST. During the six minutes the tape was open, the same calculation gave a mean of 0.264 mg/m³. In the extreme case we held the peak spectrum constant throughout the 500 m fall. In the repeated exposure case we cycled through the six minutes of readings during collection.

To reproduce the mean, open `figures/flight.csv` in the [analysis archive](../../../../website/public/study-data/sakurajima-ash/analysis.zip). The column `local_s` counts seconds since local midnight. Keep values from 53,340 inclusive to 53,700 exclusive (14:49–14:55 JST) and average `mass_upper_mg_m3` across those 257 rows. To recover the peak, take the maximum over the entire file.

For each of the 24 S4 bins we divided the count by the air volume sampled during that reading. Flow in mL/s times active sampling time in seconds gives mL. The counter sampled 1.288 L over flight A, including 0.677 L while the tape was open.

Relative humidity ranged from 31.58% to 43.44% in A, so we treated this dry event separately from rainy D. The maximum corrected PM10 during the A tape was 1,452 µg/m³, within about 4% of the paper's approximate 1,400 µg/m³. PM10 is a different quantity from mass reconstructed over the entire 0.35–40 µm spectrum. [S4 counter data](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-026-45460-x/MediaObjects/41598_2026_45460_MOESM4_ESM.xlsx) · Airborne extraction (`airborne.py`) · [Thivet et al., Fig. 4](https://doi.org/10.1038/s41598-026-45460-x)

| A conversion or uncertainty test | Mean during the tape (mg/m³) | Full-flight peak (mg/m³), where evaluated |
|---|---:|---:|
| Workbook masses, lower bin edges, 2500 kg/m³ | 0.125 | 3.812 |
| Midpoint diameter, 2700 kg/m³ | 0.192 | — |
| Upper bin edges, 2700 kg/m³ | 0.264 | 6.115 |
| Same upper edges, interpret S4 header literally as counts/s | about 0.18 | 4.158 |
| Conditional Poisson count resampling at upper edges | 0.224–0.306 | — |
| Circular resampling of 60 s blocks at upper edges | 0.171–0.358 | — |

The stored workbook masses use the lower edge, 2500 kg/m³ and π≈3.14. The paper describes 2700 kg/m³. The S4 heading says counts per second, but the integer histograms, 0.68 s median active period, 1.398 s median record spacing and independent OPC-N3 documentation favor per-integration counts. For 60 nonzero-PM10 A rows with all counts below 1.3 µm, midpoint spheres at 2500 kg/m³ reproduced corrected PM10 to a median absolute discrepancy of 0.028 µg/m³ with active period included, versus 0.520 µg/m³ using counts/s. This checks a convention against another channel computed by the same instrument. It supplies no independent optical-size calibration for ash. The 95% intervals in the table are conditional on the one measured time series. Block sampling preserves some correlation. The Poisson calculation treats observed rates as underlying intensities and misses unsampled bins or layers. [Instrument guidance](https://www.alphasense.com/faqs/) · [Independent OPC-N3 histogram conversion](https://amt.copernicus.org/articles/18/2183/) · Numerical sensitivity (`air_uncertainty.csv`)

We aligned the elapsed-only counter clock to the flight-time origin inferred from the two S3 clocks (raw UTC plus nine hours and flight elapsed time). S3 includes duplicated clocks and isolated multi-hour jumps. We rejected rows more than 3 s from the flight’s median clock offset, sorted and deduplicated timestamps, and interpolated altitude only within covered time. Event A retained 3,044 distinct clock times after excluding eight anomalous rows. Its 444 temporally bracketed S4 rows include all 257 in the tape/hover window. In B, C and D the respective matched counts were 684/686, 559/563 and 658/660. The inferred end times differ from the recorded S3 endpoint by +0.27, +0.54, −0.23 and +1.18 s for A–D. Coincidence of flight lengths supports a common start, but timestamp drift and clock offsets were not measured independently. We used the published UTC+9 tape windows and a height of at least 450 m above takeoff for the repeated spectra. In B this restricts 601 tape-time rows to 519 near flight level. In A all 257 tape-time rows are above 477 m. [S3 flight log](https://static-content.springer.com/esm/art%3A10.1038%2Fs41598-026-45460-x/MediaObjects/41598_2026_45460_MOESM3_ESM.xlsx) · Per-event coverage (`air_summary.csv`) · [Ground clock tests](ground.md)

## Ascent and descent profiles both predict about 1 µm of growth

The later A sortie sampled every 50 m layer on both ascent and descent. In each leg we averaged the per-bin concentrations by height, then replayed a seed through that profile from 500 m in one-metre increments. Each leg has its own spectrum in each layer. This replaces the assumption that a time series measured aloft persists down to the ground. Each profile is still a moving instrument’s sample on a different clock and path from the simulated seed.

| A exposure, dense 125 µm seed and 60 kg/m³ shell | Depth-mean upper-edge loading | Final diameter | Transit time |
|---|---:|---:|---:|
| S3/S4 ascent leg | 0.279 mg/m³ | 126.42 µm | 617 s |
| S3/S4 descent leg | 0.280 mg/m³ | 126.33 µm | 617 s |
| Repeated stationary tape-window record, start at first row | 0.264 mg/m³ time mean | 126.21 µm | 616 s |

Varying layer width from 25 to 100 m and the assumed clock offset by ±5 s gave 126.20–126.61 µm across both legs. We used the first and last crossings of 493 m to isolate ascent and descent. The reported 50 m profiles required no gap filling in A. Sparse layers in sensitivity runs use linear interpolation between layer centers and the nearest measured edge value at the endpoints. The event-specific WRF and ERA5 extension tests modeled wind separately. [Meteorological forcing and trajectories](transport.md)

S3 velocities describe motion of the aircraft. We did not substitute its vertical velocity for the air velocity. Layer samples (`profiles.csv`) · All 504 profile/structure cases (`profile_runs.csv`) · Profile replay (`profiles.py`)

## Geometry, added mass and speed use the same collector

Let D be collector diameter, dᵢ the fine-grain diameter, Cᵢ the mass concentration and ρₛ the density of newly deposited material. In the spherical screening case, collector mass increases by πD²ρₛ dD/2. Under overhead geometric sweep, unit capture and 0 ≤ grain speed ≤ collector speed, the collection per metre fallen is bounded by π(D+dᵢ)² Cᵢ/4. Holding the correction at its 125 µm starting value gives

```text
ΔD ≤ H Cmax (1 + 40/125)² / (2 ρₛ).
```

The 6.115 mg/m³ peak over 500 m gives 44.39 µm at 60 kg/m³, or 12.11 µm at 220 kg/m³. Doubling to 250 µm requires an average of at least 17.22 or 63.13 mg/m³ in that same geometric construction. The 44 µm estimate is our conditional screening bound. The dry density values are literature scenarios for a shell, distinct from both solid-grain and whole-aggregate densities. [Structure evidence](grains.md)

For the coupled trajectories, the mass collection rate is the sum of Cᵢ E π(D+dᵢ)² |v−vᵢ|/4. The model carries the initial core and every captured increment into the next diameter and terminal speed. We used Particula's native differential-settling kernel with unit collision efficiency for the reference and checked the study-local vectorized and Warp pair expressions against it. Native non-Stokes sphere drag at ρair=1.20 kg/m³, μ=1.81×10⁻⁵ Pa s, g=9.80665 m/s² and unit slip supplies a tabulated velocity relation. Tabulation differed from direct Particula calls by at most 0.000002 m/s on 140 diameters from 0.35 to 2000 µm. Slip has little bearing on the coarse collector, and submicron grains supply little mass. There is no fitted sticking or collision enhancement. These are individual open-reservoir trajectories. The field is prescribed and is not depleted by the test particles. Coupled solver (`model.py`) · [Native sedimentation kernel](https://github.com/uncscode/particula/blob/533f2c193bb7c7530df1443e2275ef47ca52cc9b/particula/dynamics/coagulation/sedimentation_kernel.py)

| Change in event A, all runs start at 125 µm | Effect |
|---|---|
| Vary phase, seed density (760–2700 kg/m³) and projected/volume diameter ratio (1 or 1.15) with a 60 kg/m³ shell | Final diameters 126.18–126.93 µm under repeated exposure, 153.48–172.27 µm at the sustained peak |
| Vary capture fraction from 1 to 0.25, compact core, repeated exposure | Diameter increment drops from 1.21 to 0.30 µm |
| Move air vertically at −0.25 to +0.15 m/s, positive upward, compact core, unit capture | Diameter increment 0.97–1.49 µm; duration 471–757 s |
| Put unmeasured 50 µm dense grains uniformly into the column at 100 mg/m³, 220 kg/m³ deposited shell | Continuous accretion reaches 250.5 µm but falls at 0.58 m/s |

For the shape sensitivity D is projected diameter. The seed and shell volumes at that diameter shrink by the cube of the prescribed diameter ratio. Their buoyant mass enters sphere drag at the projected area. This tests a change in area per unit mass, without claiming a unique nonspherical drag law. Forcing is updated at the nominal cadence. The repeated scenario wraps through the tape window and the single exposure uses the median of each bin afterward, a low-background scenario. The sustained peak repeats one actual 24-bin spectrum. We conserve the core plus deposited mass to an absolute tolerance of 10⁻¹⁸ kg in the continuous replay. Splitting each time step into quarters changed final diameter by at most 0.01 µm in the two 60 kg/m³ no-tail controls and 0.28 µm in the extreme low-density sustained-peak check. Fourteen thousand four hundred seconds is the integration ceiling; every reported deterministic trajectory reached 500 m. All 1,078 deterministic cases (`trajectories.parquet`) · Step-size checks (`refinement.csv`)

## Ground speeds place a stronger requirement on the collected mass

For each main-pulse pair in the 250–400 µm band, we inverted the native sphere-drag relation to infer the mass producing that speed and subtracted a compact 125 µm seed. Dividing the added mass by an intentionally generous swept volume, 500 m × π(Dfinal+40 µm)²/4, gives a lower bound on the **continuous path-average** fine loading for that object under still-air collection. This grants the final area before growth, perfect capture and stationary fine grains throughout descent. It is conditional on monotonic projected size, the drag mapping and the absence of enhanced encounters or prolonged suspension. Individual discrete hits fluctuate. Larger coarse grains require their own relative speeds and collision cross sections.

| Ground or wind assumption | Median inferred added mass | Median required mean loading | Lowest required mean loading |
|---|---:|---:|---:|
| Nominal A pulse, 121 size-speed pairs, still air | 19.74 µg | 527.82 mg/m³ | 110.15 mg/m³ |
| Same pairs, local 0.3 m/s downdraft at detector | 15.02 µg | 391.75 mg/m³ | 23.56 mg/m³ |
| Same pairs, local 0.6 m/s downdraft | 10.64 µg | 267.47 mg/m³ | 0 mg/m³ |
| Figure-calibrated count screen, 130 pairs, still air | — | 544.44 mg/m³ | 110.15 mg/m³ |

The 0.6 m/s case permits a slow observed object to be as light as the initial compact seed. This sensitivity prevents a universal mass conclusion from ground speed alone. Conversely, increasing mean swept path to compensate for the median still-air deficit at the full-flight peak would require about 43 km instead of 500 m, even with the final area held fixed. The underlying observations span individual particles and several aggregate types. This calculation asks what would be required *if* they arose from the chosen seed. Per-detection inversions (`inverse.csv`) · Window and filter alternatives (`robustness.csv`)

[Return to the Sakurajima study](index.md) · [Download the scripts and regenerate the tables](replay.md)
