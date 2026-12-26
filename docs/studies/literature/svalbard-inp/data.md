# Reproduce the Svalbard freezing study

The [study](index.md) asks how the curve between seven freezing measurements changes the predicted number of ice crystals. The [short CPU example](contrast.py) checks that the fits agree at those seven temperatures and compares the saved ice counts for both July soundings. Run the commands below from the root of a checkout of this revision.

## Check the sign reversal on a CPU

The comparison reads saved ice counts and needs only Python and Polars. If you use the complete example download, extract it first and run `python example.py` beside `figure-data.zip`. In a checkout, run the following command instead.

```bash
python docs/studies/literature/svalbard-inp/contrast.py
```

Look for agreement at seven temperatures, then compare the two 16 July lines. To trace them to the [figure tables](../../../../website/public/study-data/svalbard-inp/figure-data.zip), open `mixed.csv`. Select `day = 16`, `q = 0.14`, `w = 0.8` and `history = true` for prior wetting. This leaves one row per interpolation rule.

Subtract `freeze` from `freeze_mix` within each row. Multiply the difference and `freeze_se` by 1,000 to express both per 1,000 standard litres. Expect −3.54 ± 0.07 for `log` and +1.39 ± 0.07 for `linear`. On 15 July both differences are negative. The `coarse.csv` and `refined.csv` files compare a different pair of fits and cannot check this reversal.

## Redraw all four figures offline

Install Particula with the `data` extra. The [renderer](../../../../studies/svalbard-inp/replot.py) reads the [figure tables (ZIP)](../../../../website/public/study-data/svalbard-inp/figure-data.zip) directly. It writes the gallery SVG and three lossless WebP figures to `docs/images/svalbard-inp/`. The command needs no network, fitting or GPU. We used Pillow 11.3.0 with libwebp 1.5.0. Other encoders can produce identical pixels with different file sizes.

```bash
python studies/svalbard-inp/replot.py
```

| Figure archive member | How to read it |
|---|---|
| `reference.csv` | Descending temperature in °C, measured mean and daily limits, Ren Base and NoBac, their difference and cold-scaled NoBac, all in L⁻¹. |
| `pairs.csv`, `rise.csv` | Filters I–V in order, reconstructed counts at −12.5 and −20 °C in L⁻¹, paired means, ratio of means, two-pixel lower ratio, activity limit and excess in L⁻¹. |
| `counting.csv` | Nominal and shifted limits, five per-filter tail bounds, combined probability and combination without filter I. |
| `curves.csv` | Temperature from −10 to −25 °C every 0.01 °C, fitted dust contribution (`known`) and four cumulative spectra in L⁻¹. The first row and every 250th row after it correspond to filter readings. |
| `mixed.csv` | Sixteen pairs, identified by July day, liquid supply q (g/kg), mean ascent w (m/s), prior wetting (history) and interpolation law. The `paths` column sums trajectories across both fits. |
| `coarse.csv`, `refined.csv` | Sixteen pairs per resolution comparing the direct log fit with cold-scaled NoBac. Match by day, q, w and history. |

In the last three tables, `freeze` counts primary ice per standard litre supplied and `bottom_mass` gives ice leaving below in mg per initial standard m³. The unsuffixed columns give the direct fit. The suffixes `_mix` and `_s` denote the mixed and cold-scaled alternatives. Each difference subtracts the direct fit from the alternative. Columns marked `se` give one Monte Carlo standard error of the difference.

## Reconstruct the counts and fit the spectra

The [source archive (ZIP)](../../../../website/public/study-data/svalbard-inp/source-data.zip) preserves the digitization, soil activities and sounding levels. The [fitting script](../../../../studies/svalbard-inp/fit.py) checks the published summaries, reconstructs the six-curve limit and compares all 1,501 calculated values per fit with the figure archive. Look for a 35.02-fold rise in the paired means against a 9.54-fold limit for the six dust curves.

```bash
python studies/svalbard-inp/fit.py
```

**July comparison.** From [Ren et al., Figure1.csv](https://zenodo.org/records/24565596/files/Figure1.csv?download=1) ([Zenodo record](https://doi.org/10.5281/zenodo.24565596), CC BY 4.0), select panel (c), sort by descending temperature and retain the mean, minimum and maximum for Observation. Keep the means for Base and NoBac. Subtract NoBac from Base for the bacterial term. Multiply NoBac by the observed mean divided by the NoBac mean at −25 °C for the cold fit.

**Daily counts.** In `filters.csv`, each of six runs has seven rows in cooling order. Sampling times (UTC), standard litres and the air-to-suspension volume ratio $C_v$ come from [Tobo et al., Table S2](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs41561-019-0314-x/MediaObjects/41561_2019_314_MOESM1_ESM.pdf). We measured the top of each temperature band in [Figure 2b](https://media.springernature.com/full/springer-static/image/art%3A10.1038%2Fs41561-019-0314-x/MediaObjects/41561_2019_314_Fig2_HTML.png) at horizontal pixels 1045, 1090, 1150, 1190, 1240 and 1290, respectively. The first full-color row minus half a pixel gives $y$. The plotted count in L⁻¹ is $10^{(177.6-y)/92.25}$.

We inferred a dilution factor $d$ of 1, 10 or 100 and an integer $k$ of frozen drops out of 49 by minimizing the distance in pixels to the implied count $-d\ln(1-k/49)/(5\times10^{-6} C_v)$. This assumes 5 µL drops. The archive gives the pixel, plotted count, absolute pixel error, inferred dilution, frozen count and reconstructed concentration. Absent bands have missing readings (`nan`), infinite error and zero placeholders for $d$ and $k$. We exclude them. Moving warm and cold edges two pixels each toward a smaller rise still gives a ratio of 31.69. These are derived readings. We omitted the publisher’s artwork. Raw droplet records were unavailable.

**Activity and counting uncertainty.** We used [Kawai et al., equations 1–2](https://doi.org/10.1029/2022GL102470) and [Shi et al., Fig02_nm_ns.nc](https://doi.org/10.5281/zenodo.19617227) (CC BY 4.0). We excluded the first fill column and interpolated each soil’s active sites per gram linearly in temperature. From −12.5 to −20 °C, the largest cold-to-warm activity ratio is 9.5373. Applying the same offset to both temperatures at five points from −1 to +1 °C raises the maximum to 14.9052.

We assumed binomial counts at each temperature on each filter. For a warm freezing probability $u$, the cold probability is bounded by $1-(1-u)^r$, where $r$ is the activity ratio times warm dilution divided by cold dilution. We vary $u$ until the lower tail for the warm count equals the upper tail for the cold count. We double that probability and cap the result at one. This conservative check allows dependence within a filter. Fisher’s method combines the five values assuming independent filters. These exploratory probabilities depend on the inferred plate counts.

**Cloud inputs.** We selected levels every 50 m from [Maturilli and Kayser’s 2016 Ny-Ålesund radiosondes](https://doi.org/10.1594/PANGAEA.875194) (PANGAEA, CC BY 3.0). To recover the same levels from the [text export](https://doi.pangaea.de/10.1594/PANGAEA.875194?format=textfile), retain 4,250–4,650 m on 15 July and 4,600–4,850 m on 16 July, inclusive. In `soundings.csv` the columns are UTC time, flight ID, altitude (m), pressure (hPa), temperature (°C) and relative humidity (%). The calculation uses [Murphy and Koop](https://doi.org/10.1256/qj.04.94) vapor pressures over water and ice.

## Repeat the cloud calculation on CUDA

The [simulation](../../../../studies/svalbard-inp/cloud.py) starts from the archived spectra and soundings. Install the `gpu` extra alongside `data`. We ran [Particula 0.5.0 at the original simulation revision](https://github.com/uncscode/particula/tree/dfbb3dbeb20f8961eebd925617036832aff44ee3) with Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 1.35.2, Matplotlib 3.10.7 and Warp 1.11.1 on an 8 GiB GeForce RTX 5060 (CUDA toolkit 12.9). The simulation requires `cuda:0`.

```bash
python studies/svalbard-inp/cloud.py headline
```

This runs the two 16 July comparisons with prior wetting at 0.8 m/s. Expect the mixed fit to produce about 0.00354 fewer crystals per standard litre than the direct fit under log interpolation and 0.00139 more under linear interpolation. The two comparisons took about half a minute together.

To repeat the full set, run the three groups below. The first includes both headline cases.

```bash
python studies/svalbard-inp/cloud.py mixed
python studies/svalbard-inp/cloud.py coarse
python studies/svalbard-inp/cloud.py refined
```

The mixed group took about nine minutes and the refined group about 21 minutes on the original device. Allow more time on a shared GPU. Each command prints both fits, their difference and its sampling error alongside the saved difference. The script preserves the original case indices and seeds and checks phase and water accounting. See the [cloud methods](methods.md) for the physical assumptions and interpretation.

| Group | Time step (s) | Strata after entry | Paths per stratum per block | Blocks per fit |
|---|---:|---:|---:|---:|
| mixed | 0.125 | 128 | 3,072 | 8 |
| coarse | 0.125 | 96 | 2,048 | 6 |
| refined | 0.0625 | 192 | 3,072 | 8 |

For each fit we divide the droplets into strata by their freezing thresholds. With prior wetting, eight additional strata cover droplets already frozen at entry. We weight each stratum by its fraction of the initial population. The calculation excludes the tail that cannot freeze even at the maximum rate in the layer for the entire 40 minutes.

## SHA-256 checksums

```text
15db83dac755794c7299d72dd72201f773a41596ed8babba6cdaef765c635b12  figure-data.zip
566e33647618da53cb0fbb2e5346d48794f940c6b6ccc67b4e6cae1bd7227920  source-data.zip
dbc31d6a26a4feaee72396c26a2567b4c80b810e967a1f4e5727876e501c2af7  Figure1.csv
676dca11d0ae996c2915c882a581002a03b5f0fea33bf4db82dec03c0f680e80  41561_2019_314_Fig2_HTML.png
726407f827db27a2a8d15135db4aac43d3e64a87fec2af7c1466eebe48664170  Fig02_nm_ns.nc
```
