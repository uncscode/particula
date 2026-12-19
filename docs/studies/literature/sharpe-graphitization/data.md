# Reproduce the heated aerosol study

The [study](index.md) separates reported observations, readings of published figures, a reanalysis of archived scans and synthetic heating experiments. To check the dilution result, run the [short example](dilution.py) after extracting its supplied ZIP. For the figures and full calculation, start in the root of this Particula checkout with the `data` extra installed. Use one CPU thread. No GPU, network or private input is needed once the two compact archives are present.

## Redraw the figures

Download the [source tables](../../../../website/public/study-data/sharpe-graphitization/source-data.zip) and [figure tables](../../../../website/public/study-data/sharpe-graphitization/figure-data.zip) if they are missing. Keep the archives intact in `website/public/study-data/sharpe-graphitization/`. The [renderer](../../../../studies/sharpe-graphitization/replot.py) reads named CSV members and writes nine lossless WebP figures and the square SVG to `docs/images/sharpe-graphitization/`. The redraw skips the fitting and simulation steps.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
python studies/sharpe-graphitization/replot.py
```

The reference calculation used [Particula 0.5.0 at this source revision](https://github.com/uncscode/particula/tree/c4e8c951090ff7c018a81cddef6ed74732e1b20a), Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0, Matplotlib 3.10.7 and Pillow 11.3.0 on Linux. Use the study files from the checkout containing this page.

## Run the analysis from compact inputs

The [analysis driver](../../../../studies/sharpe-graphitization/run.py) reports the Particula version and import path. It recomputes the geometric limits, spectral comparisons, instrument controls, particle trajectories, fits and uncertainty tests. Allow about a minute on one CPU. The optional full archive preserves additional parameter combinations and individual plot-reading tests.

```bash
study=studies/sharpe-graphitization
out=.artifacts/sharpe-replay
mkdir -p "$out"
cp website/public/study-data/sharpe-graphitization/source-data.zip "$out/"
python "$study/run.py" --source "$out/source-data.zip" \
    --output "$out/figure-data.zip" --full "$out/full.zip"
python "$study/replot.py" --data "$out" --output "$out/figures"
python docs/studies/literature/sharpe-graphitization/dilution.py
```

### Check the worked example

The last command reads the shipped figure archive. Each percentage below gives dry mass retained relative to inlet mass. The evaporation fit changes between rows.

| Simulated 400 nm run | Evaporation alone | With conversion |
|---|---:|---:|
| Hot outlet after eightfold dilution, 0.9 s | 46.42% | 62.56% |
| Cooled after 9.4 s at a 300 °C setting, with vapor removal | 29.38% | 57.11% |
| Cooled after 9.4 s at a 235 °C setting, with vapor retained | 63.25% | 43.31% |

The last row uses an evaporation fit that allows different inlet compositions at 200 and 400 nm. That fit also reproduces the 57.11% reading at 300 °C. The [cooling comparison](decision.md) explains why that changes the test.

### Check the regenerated tables

| Comparison | Expected result |
|---|---|
| [Projected shrinkage](evidence.md) at 200 °C | The mean cubed diameter ratio has an upper limit of 0.5433 for X1 and a lower limit of 0.8133 for X2. |
| [Separate X2 scans](scans.md) | The pooled post-edge signal in the stack divided by that in the map is 0.7349. |
| [Three hot-outlet readings](heating.md) | Both models retain 0.452326 at 200 nm for 0.9 s and 0.630245 and 0.626155 at 400 nm for 0.9 and 9.4 s, respectively. |
| [Two sizes after cooling](bound.md) | With conversion, the long run with vapor removal minus the short run without removal gives 0.11695. |
| [Temperature reversal](decision.md) at 9.4 s | With vaporization enthalpy at 140 kJ/mol and the original conversion parameters, retention falls 8.62 percentage points. Product accounts for 86.5% of the hotter residue. |
| [Dilute comparison](bound.md) at 5 µg/m³ | Without a separator, the reference conversion model gives a rise of 14.28 percentage points. The conditional evaporation limit is 8.01 points. |

Floating-point details and archive compression can vary across platforms.

### Where each number comes from

Names in the next two tables omit `.csv`. Unless marked as percentages, ratios are fractions. Energies use eV, temperatures °C, times seconds and projected particle diameters nm unless the name specifies pixels.

| Source tables | Content and units |
|---|---|
| `tem`, `segments`, `montage` | Figs. S2–S5 marker centers, calibrated diameter limits, sampled columns and contiguous vertical runs. Montage coordinates, intensities and area-equivalent pixel diameters refer to Fig. S3. |
| `sp2`, `trace`, `fit` | Table S2 values, blue spectrum pixels and printed optical densities, calibration anchors and upper edge of the red fitted peak in Figs. S10–S11. |
| `inventory`, `coverage`, `prior`, `full` | Counts of map and stack objects, footprints and timing, X2 aperture means and individual full-stack optical signals. Header times have no specified time zone. |
| `pairs`, `variants`, `cores` | One row per matched particle or perturbation. Prefixes `m_` and `s_` refer to the map and stack. Coordinates are in µm. Signals are integrated optical density in µm². Core screens report pixel counts. |
| `blanks`, `optical`, `standards` | Residual blank optical density, transmission resampling tests and sulfate–sucrose field sums. |
| `smps`, `poulain` | Dry mobility measurements per log₁₀ diameter interval, normalized to litres of waste condensate, and Table A1 flow, minimum time and downstream volume ratios. |

| Figure tables | Use |
|---|---|
| `ranges`, `gaps`, `rank`, `weighting` | [Size reconstruction](evidence.md), error at which the gap closes and montage sensitivity. Power 1, 2 or 3 denotes diameter, area or volume scaling. |
| `bands`, `limits`, `offsets`, `shape`, `selection` | Spectral windows, inverse enrichment, additive baseline and missing-particle tests. |
| `fields`, `sensitivity`, `backgrounds`, `core_screen`, `resolution` | [Scan comparisons](scans.md) by field and material, with alternate masks, energy backgrounds and spatial resolutions. |
| `recipes`, `inversion`, `surrogates`, `budget`, `equality` | Standard mixtures, apparent volumes in µm³, coefficient changes and blank sensitivity. |
| `plateau`, `fast_check`, `weighted`, `refinement` | [Time comparison](heating.md), independent integration errors, distribution weights and the exact branching example. Zero diameter denotes the equal-volume average. `rise` is the heating fraction of the duration. |
| `number`, `collisions` | Matched fits and concentration changes. `loading` and `large_load` are µg/m³ at 298.15 K (divide by 1,000 for mg/m³), `saturation` is mg/m³, number cm⁻³, diffusivity m²/s, molar mass kg/mol, activation J/mol and wall loss s⁻¹. `gross` counts every return. |
| `cooled`, `tube` | [Cooling tests](decision.md). The cooling time divided by heating time is `ratio`. The long path loses fraction `capture` or `strip` of its available vapor. Tube diameter labels refer to particle size in nm. The grid uses `n` radial annuli. |
| `composition`, `temperature`, `split`, `tube_temperature` | [Single-size test](decision.md). The first table changes inlet composition across sizes. The others repeat the same 400 nm feed at several temperatures, calculate the 300 minus 235 °C contrast and check it in an axisymmetric tube. `two_feeds` uses the 400 nm composition of the evaporation fit. `retained` is the conversion yield. `export` includes gas removed and lost product. |
| `sign` | [Direction of the temperature response](decision.md) at 3.1 and 9.4 s. The compact archive retains both figure slices for each time. The full archive contains all 720 combinations. Enthalpy and activation energy are J/mol, `multiple` scales the reference conversion rate, `share` is product mass divided by retained mass in the hotter run. |
| `dilute`, `dilute_trials` | The same two-temperature comparison without the separator, low loadings in µg/m³, wall loss in s⁻¹, and numerical challenges with three volatile species. |
| `stress`, `null`, `power`, `purity` | [Rate and gas tests](bound.md), pure evaporation checks, simulated rejection counts and multiply charged particles. Read `eligible` before interpreting any margin. |

In `number` select `wall=0` and `equal_mass=false`. Use `multiple=1` for the three original readings. To change only the large feed, retain the original 200 nm reading and take the 400 nm rows at `multiple=0.125`. The rows marked `equal_mass=true` at `multiple=1` instead raise the small feed to the original large loading. The mixture stress tests use seed 127832. The power calculation uses three random streams from seed 127851.

To check how often a falling curve hides substantial conversion in the [sensitivity calculation](decision.md), use `sign.csv` from the regenerated `full.zip`. Select `seconds=9.4` and `enthalpy<=140000` (288 rows). Of the 55 rows with `share>=0.8`, 27 have `difference<0` and 15 have `difference>0.08`. Each row compares two temperatures for one set of model parameters.

## Reconstruct the compact inputs from original files

This optional step requires network access for the original downloads and Poppler `pdfimages` (tested with 26.11.0). The [extraction script](../../../../studies/sharpe-graphitization/extract.py) retains the calibration, source table transcriptions and file selections. It checks the input digests before accepting the reconstruction.

1. Save [Sharpe et al.’s supplementary PDF](https://ndownloader.figshare.com/files/71602292) as `si.pdf`. [Version 1](https://doi.org/10.6084/m9.figshare.35050379.v1) is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transcribed Table S2 and digitized Figs. S2–S5 and S10–S11. The [main article](https://doi.org/10.1080/02786826.2026.2759833) was available to us in abstract only. We found no raw scans linked to the heating comparison.
2. Save the [Morales et al. PURR bundle](https://purr.purdue.edu/publications/4129/serve/1?render=archive) as `morales-bundle.zip`. Use [version 1.0, CC0](https://doi.org/10.4231/XR71-ZM27) with the outer archive intact. The [reader](../../../../studies/sharpe-graphitization/scans.py) uses acquired frames only, retaining their header indices even when an energy plane is missing. The identifiers in `pairs` select all matched fields.
3. Use the [Fraund et al. OSF project](https://doi.org/10.17605/OSF.IO/27RZX), file [Standards STXM Data.zip](https://osf.io/download/7zvfa/), version 1. The full file is 4.25 GB. The optional [range downloader](../../../../studies/sharpe-graphitization/fetch_standards.py) uses curl to fetch only the headers and frames for the twelve sulfate–sucrose Stage C short stacks. If the server does not support ranges, supply the whole downloaded ZIP as `standards.zip`. We found no explicit project license and distribute only derived summaries.
4. The elemental absorption coefficients come from [Fraund’s archived MATLAB code](https://github.com/MFraund/OrganicVolumeFraction_StandardAerosols/blob/a108821f7798c29af589c168741a0c9026976c44/PreToPostRatioVolFrac.m). Our [inversion](../../../../studies/sharpe-graphitization/inversion.py) uses the mass of eight hydrogens in the ammonium sulfate denominator, giving 132 instead of 140 g/mol. This changes absolute sulfate volume but cancels in the absorption coefficient ratio.
5. The driver includes our transcription of [Poulain et al. (2014), Table A1, p. 10156](https://doi.org/10.5194/acp-14-10145-2014), under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). We sorted by minimum residence time for the figure.

With `study` and `out` as above, put the original files in `$out`. Skip the first command if you have the complete standards archive.

```bash
python "$study/fetch_standards.py" "$out/standards.zip"
python "$study/extract.py" "$out/si.pdf" "$out/morales-bundle.zip" \
    "$out/standards.zip" "$out/rebuilt.zip"
sha256sum "$out/rebuilt.zip" "$out/figure-data.zip"
```

### Reference SHA-256 values

```text
bd91182230af15792743709bab23ee5e2d6fc8b3a3382464b4edc4ba8623c11f  source-data.zip
c55e9dd5ce20e58eca65b92ee56e0d750509b2290795e41d8972fb13564ece6e  figure-data.zip
818ed126282d528722f6a893b014d2e427fce2675bb1913fdb5f483c529d048b  si.pdf
4d039fd0580a638d68b79b4f228f7cb7bfce3fe54df42b18404857fc1f051185  morales-bundle.zip
a5af49dd8fa59c178b8cd681f3c2e1f2d1a5bdb28209b52cd97913b67ffc29cd  STXM.zip
8c60392ddd72ff80ca31a6e5c09e36cc8a84f4eaea70cee5ef36e87da666a26c  SMPS.xlsx
dd859ffc49bac06eadb615e54050e37aec44fbe8a14e0328b0be18ef3435a33a  complete standards ZIP per OSF
58c996833a6c62766e8d02db79254b99e537c74143402f73a15e47cab09d7e27  selected standard bytes
22ae4f9e0d673ec7a91531b2e13880960d4cb5f116919c500f7a17ecd2a76d8d  PreToPostRatioVolFrac.m
740c73eba9a49df64fd83681201e58d11dcc647c1187d092ea3e3b18152677f6  Poulain PDF
```

The standards digest concatenates the bytes of each header in sorted path order followed by its sorted frames, including both scans excluded from the recipe test. The PURR checks use the nested archives in case the repository regenerates its outer wrapper. Raw rasters and source PDFs remain with the original repositories.
