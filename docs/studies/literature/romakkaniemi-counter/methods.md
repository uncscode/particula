# How the counter thresholds were calculated

The [paired comparison](index.md) tests whether changing the sheath vapor amplifies the effect of changing the sample vapor. We used published measurements and model curves to select plausible counter settings. We then simulated both vapor changes at each selected setting.

## Reconstruct the published comparison

We digitized [Romakkaniemi et al. (2014), Figures 1–3](https://amt.copernicus.org/articles/7/1377/2014/amt-7-1377-2014.pdf) under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The source PDF has SHA-256 `1c6da9cfda0ac841814f39c045f9a5f123667bb76ddbf8a94693daac17f14a50`. We converted pages 4 and 5 to SVG with Poppler, applied the path transforms and scaled coordinates to each plot frame. For Figure 3, the horizontal axis spans 0.1–0.8% and the vertical axis spans 20–140 nm after conversion from micrometers. We averaged the four vertices of each green cross and kept the separate coordinates of the red and blue curves.

We interpolated log diameter against log supersaturation within each curve. Straight segments on the original axes raise the mean evaporation-model discrepancy from 1.88 to 2.23 nm. The difference indicates sensitivity to curve reading. The archive keeps extra digits for numerical replay. The graph cannot establish experimental precision at that scale.

We fitted one [κ-Köhler hygroscopicity](https://doi.org/10.5194/acp-7-1961-2007) to the ten red points by minimizing squared diameter errors. Particula uses saturation ratio 1 + s/100 for supersaturation s in percent and a Kelvin length of 2.1 nm. The fitted κ was 0.64108. At 0.404% the equilibrium diameter was 50.86 nm.

## Follow the particle through the counter

We used a 2.3 mm sample radius inside an 11.5 mm column radius. We fitted radial diffusion in parabolic flow to the Figure 1 modeled centerline nitric acid profile (10 ppb at both inlets), using its logarithmic concentration axis and an absorbing wall. A 384-ring calculation gives a transport coefficient of 5.30 per meter. Flow-weighted concentrations in the sample core drive the particle model. Ammonia travels through the diffusion calculation at 2.10/1.51 times the nitric acid rate. The gas profiles act as external reservoirs.

We shifted the water profiles from Figures 1 and 2 to the requested peak. Figure 2 describes a 90% ammonium nitrate and 10% ammonium sulfate mixture by mass. We borrowed only its modeled water profile for the pure-salt runs. The model uses either profile or blends their deficits from peak in log supersaturation between 0.207% and 0.413%. An exponential joins each profile to the inlet humidity. A particle crosses 0.5 m at constant speed. Particula supplies Kelvin radii for the curved liquid surface. The study solver advances water and salt volumes relative to initial dry volume. Water activity equals water volume divided by water volume plus κ times salt volume.

Ammonia and nitric acid exchange in equal molar amounts. The surface pressure product follows [Mozurkewich (1993), equations 34–38](https://doi.org/10.1016/0960-1686(93)90356-4). At one atmosphere we divide the product in nbar² by 1.01325² to obtain squared ppb equivalents. Above water activity 0.997 the product scales with the square of the remaining activity deficit. The model assumes liquid exchange and omits gas depletion by the particle population.

The solver finds the initial dry diameter that reaches 1 µm wet at the exit. We use this optical threshold as a proxy for D₅₀ in a narrow symmetric scan. A large wet particle can cross it without activating. For each case we subtract the difference between the frozen-mass exit threshold and the equilibrium diameter from both paths.

## Select the same cases for both routes

We tested a 304 K reference and 128 scrambled Sobol points (seed 132026). They span 296–311 K, accommodation 0.35–1, transit 9–14 s, exchange onset 0–18 mm, inlet relative humidity 63–86%, water growth coefficient 0.8–1.4 × 10⁻¹⁰ m²/s and three humidity profiles. The seventh Sobol coordinate has no effect for pure salt.

At each of eight settings, subtract the frozen-mass threshold from the simulated threshold with 0.1 ppb of each gas in both streams. Compare that shift with the published evaporation curve minus the fixed-mass curve and separately with the measurements minus the fixed-mass curve. We required a root mean square error of at most 2 nm against either series. Nineteen cases matched the model, 24 matched the observations and eight matched both. These 35 cases reuse the same paper for selection. The 2 nm line for the later gas comparison serves a separate illustrative purpose.

### Does the selection rule matter?

For each case, the paired increase equals the two-stream gap minus the sample-only gap. Every minimum is positive. The last column counts two-stream gaps above the illustrative 2 nm line.

| Reference series within tolerance | Minimum increase (nm) | Median increase (nm) | Two-stream gap above 2 nm |
| --- | ---: | ---: | ---: |
| Measurements only | 0.70 | 1.30 | 4 of 16 |
| Published model only | 0.73 | 1.51 | 5 of 11 |
| Both series | 1.00 | 1.44 | 1 of 8 |

The two series share a fixed-mass reference. Requiring agreement with both tightens selection without providing independent validation. The gas-free sheath and 3 ppb challenge lie outside the screening conditions.

### Does the optical cutoff matter?

We repeated the calculation at wet exit diameters of 0.8, 1.0 and 1.2 µm for the median two-stream response (case 45) and the largest (case 31). In both cases the two-stream shift remained larger at all three cutoffs. Each gap changed by less than 0.002 nm from its 1 µm value, comparable to the dry root tolerance. This check covers two cases and does not establish the response of a real detector.

The paired runs use a backward differentiation formula with relative tolerance 10⁻⁵, maximum step 0.12 s and dry root tolerance 0.002 nm. For case 31 the replay checks both differences with Radau at 10⁻⁷ and 0.04 s. The sample-only gap changed from 0.4945 to 0.4959 nm, and the two-stream gap changed from 2.8729 to 2.8716 nm. The last displayed hundredth can therefore depend on solver settings.

The replay also adjusts the high-vapor supersaturation to match the low-vapor threshold, then repeats that water change with a nonvolatile κ = 0.61 standard. [Later horizontal counter tests](https://doi.org/10.5194/amt-18-5649-2025) used ammonium sulfate under different thermal conditions. They illustrate a standard calibration but do not validate the paired nitrate response.

## Redraw or rerun the study

The [counter archive](../../../../website/public/study-data/romakkaniemi-counter/counter.zip) contains the following CSV tables. Diameters and offsets are in nm, axial distances in meters and water supersaturation in percent.

- `models` and `observations` contain Figure 3 nodes and measured settings. Red denotes fixed mass, blue includes evaporation and `reference_nm` is the Particula fit.
- `wall`, `humidity1` and `humidity2` contain relative gas concentration and the two supersaturation profiles by distance.
- `screen` gives frozen and low-vapor thresholds by case and setting. In `pairs`, `both` marks vapor in both streams, `trace` means 0.1 ppb and `dose` means 3 ppb per gas. Each case occurs once per route.

To reconstruct one line in [Figure 1B](index.md#what-changes-when-the-sheath-carries-vapor), select both rows for case 31 in `pairs.csv`. Within each row subtract `dose_nm` from `trace_nm`. The gap is 0.4945 nm with a clean sheath (`both = false`) and 2.8729 nm when both streams change (`both = true`). Subtract the first gap from the second to get the 2.3784 nm increase for this case.

The common offset cancels within each row. You can check each subtraction against `corrected_delta_nm` directly. To find the median increase, repeat the pairing by `case` before taking the median over all 35 lines.

Use a checkout containing this study with Python 3.12, Particula with the data extra, NumPy, SciPy, Matplotlib and Pillow. The saved run used NumPy 2.3.4, SciPy 1.16.2, Polars 1.39.3 and Matplotlib 3.10.7. Run the commands below from the repository root.

The [plot script](../../../../studies/romakkaniemi-counter/replot.py) reads the archive offline. The [simulation](../../../../studies/romakkaniemi-counter/simulate.py) refits the reference and transport, selects cases from saved thresholds and recalculates both routes on CPU. The paired replay took about four minutes on an AMD Ryzen AI 9 HX 370 using Particula revision `b4f5420da155837965083e2ed409dd3f8899fb8b`. The [detector check](../../../../studies/romakkaniemi-counter/detector.py) prints the twelve cutoff comparisons. For a longer run that recalculates all 2,064 screening thresholds first, add `--full` to the simulation command.

```bash
python studies/romakkaniemi-counter/replot.py
python studies/romakkaniemi-counter/simulate.py
python studies/romakkaniemi-counter/detector.py
```

Expect median differences of 0.23 and 1.61 nm. The replay checks individual thresholds and differences to 0.01 nm. The archive SHA-256 is `5e5404c2569298e0954a3bf2ffcc08c446a05a8ba154ef3931d7a9a30e3b2a99`. The [short example](contrast.py) recomputes the case groups, shifts and counts from saved values.
