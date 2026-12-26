# Reproduce the Mount Helmos comparison

The [Helmos study](index.md) compares the cloud droplets inferred by a probe with the number of missing nuclei needed for half activation. The [worked example](bound.py) checks that comparison on a CPU. The figure archive contains the values for that calculation and the response curves from the two 05:29 cloud reconstructions. You can redraw both figures and the graphical abstract without fetching data, fitting curves or running the parcel solver.

## Redraw the figures offline

Start at the repository root with Particula and its `data` extra installed. The [plotting script](../../../../studies/helmos-activation/replot.py) reads the [figure tables (ZIP)](../../../../website/public/study-data/helmos-activation/figure-data.zip) and writes two lossless WebP images and a vector SVG to `docs/images/helmos-activation/`. The example should print a shortfall of 69.69 nuclei/cm³ at 05:29 and an activated fraction of 35.5%.

```bash
python studies/helmos-activation/replot.py
python docs/studies/literature/helmos-activation/bound.py
```

Times are UTC. The full record spans October and November 2021. Particle and droplet counts are concentrations per cm³, supersaturations are percentages, radii are in µm and dry diameters are in nm. The integer `i` numbers the 12 warm November intervals from zero in time order. Intervals 2 and 3 start at 04:17:30 and 05:29:30 on 22 November.

| Figure table | What it records |
|---|---|
| `bounds.csv` | Six intervals in plot order. The circles give the probe estimate `D` and the diamonds the minimum addition `need`. The bars in the graphical abstract use the 05:29 row. Subtract `D` from `need` to get `short`. The mean response `count` at peak `p` and the fitted `plateau` give the bound. The original and lowest restored midpoints are `median` and `sMin`. |
| `scan.csv` | The ten nominal settings `pct` in ascending order. The two fitted counts define `fitMin`, `fitMean` and `fitMax`. The 115 and 180 nm simulations give `a` and `b`. |
| `mix21.csv`, `mix33.csv` | The 180 m comparison at 21 and 33 speeds. Read `N3` as drops at least 3 µm across, `S` as the mean peak, `Re` and `Rmean` as pooled and mean radii, and `fitS` as the fitted midpoint. The interpolated half-number points before and after the inlet are `full` and `sample`. `dist` is the sum of absolute bin errors divided by measured total number. `maxwater` is the largest water drift in kg per kg of dry air. |
| `factor.csv`, `challenge.csv` | The 155 m tests at 21 and 33 speeds. At 05:29 add 1 to the baseline code for larger particles, 2 for more particles and 4 for slower ascent. At 04:17 only size changes. The 33-speed calculation retains just the two cases for each time. Use `C6` or `hard6` for the simulated count at 0.6%. |
| `screens.csv` | Counts per interval after each successive [screen](methods.md#similar-fitted-midpoints-can-hide-different-sampled-populations). The final column adds the optional requirement that the initial count agree with the lower station within 10%. |

In the 180 m tables, multiply the probe estimate `D` by `mult` to get the added number concentration. Multiply the measured spread `sw` by `speed` / 0.7 to get the updraft distribution’s scale in m/s. The column `dV` gives the initial number minus the valley number. The changes from 10% more particles and 10% faster ascent are `dnum` and `dvel`, called `number` and `ascent` in the finer 155 m table.

The CPU example finds six shortfalls even with the 1% cutoff. The [sensitivity table](index.md#the-assumed-air-volume-and-upper-count-can-change-the-answer) finds four because it also changes the assumed air volume. To check both results, select `i = 3` in `bounds.csv` for 05:29 UTC and keep the full precision of the fields until the last step.

| Test at 05:29 | Calculation from the archived fields | Shortfall (nuclei/cm³) |
|---|---|---:|
| Fitted plateau, reported volume | `plateau - 2 * count - D` | 69.69 |
| CPU example with the 1% cutoff alone | `top - 2 * count - D` | 40.46 |
| Air conversion alone (`standard`) | `factor * (plateau - 2 * count) - D` | 31.16 |
| Conversion and cutoff (`capped`) | `factor * (top - 2 * count) - D` | 9.39 |
| Also raise the probe estimate (`raised`) | `factor * (top - 2 * count) - 1.158 * D` | −3.47 |

Here `top` is the fitted response at 1% supersaturation. Apply the volume factor to both counter values and leave the probe estimate in ambient units. Count positive results across all six rows to recover the number of windows still short. A negative value means the hypothetical supply exceeds the minimum.

## Rebuild the timed sample from nine workbooks

The [source tables (ZIP)](../../../../website/public/study-data/helmos-activation/source-data.zip) are adapted from [Romanos Foskinis and colleagues, EnviDat 537, version 1.0 (2024)](https://doi.org/10.16904/envidat.537) for [Drivers of droplet formation in east Mediterranean orographic clouds](https://doi.org/10.5194/acp-24-9827-2024). We selected and aligned rows, averaged the fits and hourly measurements, calculated bounds and added Particula outputs. Both data archives are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We read workbook cells directly. No points were digitized.

The [extraction script](../../../../studies/helmos-activation/observations.py) requires network access and openpyxl 3.1.5. It checks the [workbook URLs and SHA-256 hashes](../../../../studies/helmos-activation/sources.json) before reading the sheets. It writes the five source tables and `bounds.csv` to `.artifacts/helmos-activation/`. Compare the resulting files with their namesakes in the two ZIPs. The parcel script reads the archived inputs, so new downloads leave its results unchanged.

```bash
python studies/helmos-activation/observations.py
```

| Source table | Selection and units |
|---|---|
| `pairs.csv` | All 163 exact time matches from Figures 6 and 7. Empty fields are missing. Use Figure 6 for droplet number and Figure 7 for the midpoint and peak, with suffix `_7` for repeated fields. HAC denotes the summit and VL the lower station. |
| `samples.csv` | Figure S3 droplet counts and effective radii matched to S4 times by radius sequence, with the original layer label. |
| `fits.csv` | Figure 4d interstitial worksheets from both air-mass classes. The midpoint `sx`, plateau `E`, slope `C` and coefficient of determination `R2sx` describe fitted spectra. The repeated rows provide time weights. |
| `forcing.csv` | For each window, `D` and `R` give the probe count and mean radius. `centered` gives the count for the alternative timing. `strict` flags complete fits with matching midpoints and sufficiently large droplets. `match` flags a droplet count within 25% of the lower-station prediction. Nearest-hour fields have prefix `hour_`. Overlap averages use temperature in °C, pressure in hPa, activation temperature in K, and updraft spread `sw` and horizontal wind toward the lower station `along` in m/s. |
| `sizes.csv` | Signed 40-bin concentrations from Figure 5, weighted by overlap with each window. `event3` supplies the 05:29 cases. The normalized activated distribution from Figure 5 SD supplies one alternative in the initial screen. |

Include samples at the window start and exclude those exactly 72 minutes later. Keep the two instrument clocks separate. For example, the first probe record in the 05:29 window is at 05:32:00 and the first counter entry at 05:32:30. The [alignment and bound](methods.md) explain why these records can be compared over the full interval.

## Repeat the parcel calculations on CUDA

The [simulation script](../../../../studies/helmos-activation/parcels.py) uses `cuda:0`. Keep the published scripts and archives together. For the original solver, install [Particula at the execution revision](https://github.com/uncscode/particula/tree/df39c22f10f7743d6b91e61b88ce8e4394842c39) with the `data` and `gpu` extras in a separate environment. We used Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0, Matplotlib 3.10.7 and Warp 1.11.1 on an 8 GiB GeForce RTX 5060. The simulation uses fixed updraft speeds without random sampling.

Start with the 198 trajectories behind the 05:29 comparison. The script checks all ten counter levels, the cloud peaks and the two perturbations against the saved values. Expect mean peaks of 0.471% and 0.263%. Each stage writes a separate CSV under `.artifacts/helmos-activation/`.

```bash
python studies/helmos-activation/parcels.py headline
```

Run each remaining stage independently. The commands below repeat the coarser 180 m comparison, the 155 m paired contrasts, their finer endpoint checks and the original 6,300 steady ascents. The last step should retain 359 cases.

```bash
python studies/helmos-activation/parcels.py check21
python studies/helmos-activation/parcels.py factor
python studies/helmos-activation/parcels.py challenge
python studies/helmos-activation/parcels.py screen
```

The original investigation used 14,613 trajectories plus a 198-trajectory check, about 3.3 hours of aggregate solver work. The public commands cover the reported comparisons and omit exploratory runs. The initial screen took about 41 minutes on that device. Replaying the two 05:29 cases took about 13 minutes. Solver versions and hardware can change the last digits.

## Verify the downloads

Compare the SHA-256 digest of each download with its reference value.

- `figure-data.zip` — `cb97f1670a5d6b33bee919c333880a991e607dfba5c157ab1b2107f0d68b6f58`
- `source-data.zip` — `595c9c3855316480213166612c14c59aa37489e7e8efd280618d8bbfad098493`

[Return to the study](index.md) · [Read the methods](methods.md)
