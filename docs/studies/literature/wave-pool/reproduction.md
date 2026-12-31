# Reproduce the sea spray transport comparison

You can check [how settling changes airborne composition](index.md) on a CPU using the archived data.
The reference calculation, figures, and worked example all run offline.
Only the full plume simulation needs CUDA.

## Redraw both figures and check the measured contrast

Use Python 3.12 with Particula’s `data` extra.
Leave the [plotted values](../../../../website/public/study-data/wave-pool/figure-data.zip) and [source measurements](../../../../website/public/study-data/wave-pool/source-data.zip) in their ZIP files under `website/public/study-data/wave-pool/`.
From the repository root, redraw the figures, check the deposition speeds, and follow two mixtures downwind.

```bash
python studies/wave-pool/replot.py
python studies/wave-pool/analysis.py
python docs/studies/literature/wave-pool/transport.py
```

The [renderer](../../../../studies/wave-pool/replot.py) writes `toc.svg` and `transport.webp` to `docs/images/wave-pool/`.
The [reference calculation](../../../../studies/wave-pool/analysis.py) should give a magnesium-to-solids deposition speed ratio of 1.511 and settling fluxes of 2.497 and 2.627 mg/m²/day.

To run only the [worked example](transport.py), extract its full download and run `python example.py` alongside `figure-data.zip`.
For the first constant-mixing case, magnesium’s share falls by 3.08% relative to its starting value when a band of drops carries extra magnesium.
The median decline across all 192 cases is 3.16%.

## Trace the measurements to the workbook

[Johnson et al. (2026), Table 2](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2025JD045479) gives the two airborne concentrations in `filter.csv`.
The [OSF record](https://doi.org/10.17605/OSF.IO/649G2) links to the [workbook](https://osf.io/download/6a46822ccd41308a0e44f757/) with individual plate fluxes and size distributions.
The workbook carries a public-release statement.
We found no separate reuse license in the OSF metadata.
Check the original terms before redistributing the workbook.

- **Collector fluxes.** Map rows 2–13 of `Dry Deposition Data` to `collectors.csv` in sheet order.
  The three middle-right plates are rows 5–7.
  Preserve replicates A, B, and C and exclude the lateral group from fitting.
- **Optical spectra.** In `153_7 cm (Middle Right)`, read the datetime in column D and the 16 radius bins in E–T.
  Remove exact repeats of time and spectrum.
  Group by the integer part of the workbook datetime, 45552 for 17 September and 45553 for 18 September 2024.
  For each bin, retain the full daily mean and the mean for readings at or below that day’s tenth percentile of summed particle number.
  The two counts in `optical.csv` give the number of readings in each mean.
  The [methods](methods.md) explain how the optical conversion affects the mass estimates.

## Read the archived calculations

| File in `figure-data.zip` | Contents |
| --- | --- |
| `example.csv` | Occupied size bins for setting zero with constant mixing. Each row gives radius (µm), total dissolved solids (µg/m³), magnesium mass fraction, and effective settling speed (m/s). |
| `transport.csv` | One row per model and depth. The 10th, 50th, and 90th percentiles give relative changes in magnesium share (%). Magnesium loss is the median decrease in concentration (µg/m³). |
| `fits.csv` | Counts of passing cases by mixing gradient and test. The test determines how to read the column codes below. |
| `replay.csv` | Initial and retained counts after changing the seed or halving the time step. |
| `split.csv` | Cases and spectra that passed both checks, with minimum and median differences in magnesium share between coarse and fine drops (percentage points). |

For the two aggregate optical targets, `r01` excludes splash and `s01` allows it.
The four-band test with splash is `s11`.
For these three tests, column codes 0–3 denote uniform spray, a collector residual, enrichment over a size interval, and enrichment above a threshold, respectively.

For the expanded uniform-spray tests, `uniform`, `0.0344`, and `0.036` specify splash magnesium fractions of 3.51%, 3.44%, and 3.60%, respectively.
Column codes 0–4 now refer to relative uncertainties of 10%, 12.5%, 15%, 17.5%, and 20% in the filter ratio.
In `replay.csv`, law codes follow `s11` except that 0 uses the expanded uniform grid at 15% uncertainty.

For example, filter `fits.csv` to `column = 2` and sum `passing` across the three gradients **within each test**.
With `test = s11`, the column selects enrichment over a size interval.
All 64 settings passed for each gradient, giving 192 fits.
With `test = uniform`, the same column selects 15% filter uncertainty for uniform spray without a collector residual.
The counts are 63 + 63 + 60 = 186.

To check the effect of a shorter time step on that uniform model, use `run = fine` and `law = 0` in `replay.csv`.
Only 72 settings entered this check, of which 70 fitted initially and 43 still passed at the finer step.
The [methods table](methods.md#finer-steps-disqualify-some-fitted-mixtures) compares them with the other composition rules.

## Regenerate the plume and fits

The research runs used Particula 0.5.0 at `63656a0e49d4a0464d61ade90c32bdf1f0834bff`, NumPy 2.3.4, SciPy 1.16.2, and Warp 1.11.1 on an NVIDIA GeForce RTX 5060.
The figures use Matplotlib 3.10.7 and Pillow 11.3.0.

Install the `gpu` extra alongside `data` for the full calculation.
Run the published scripts from this checkout, using an empty scratch directory for the simulated trajectories’ residence times and settling fluxes.
Allow roughly three hours on comparable shared hardware.

```bash
python studies/wave-pool/plume.py .artifacts/wave-pool
python studies/wave-pool/fit.py .artifacts/wave-pool
```

The [plume simulation](../../../../studies/wave-pool/plume.py) launches 8,192 trajectories per size and launch scale in blocks of eight settings.
Sobol seed 101 sets the plume parameters.
The main and finer runs use seed 1000 plus 48 times the zero-based block index.
The independent check adds 170000 to the seed and omits the last block with increasing mixing.
The finer run uses the first three blocks of each mixing profile.

The [fit and transport script](../../../../studies/wave-pool/fit.py) prints counts of passing cases and unrounded quantiles by depth.
It holds the fitted source weights fixed during the numerical checks.
The transport summary uses all original passing four-band cases with splash.
The filter comparison uses enriched spectra that passed both numerical checks.
CUDA accumulation order and nearly tied fits can shift individual values across runs.

## Verify the inputs

| File | SHA-256 |
| --- | --- |
| OSF workbook | `1def0b9ae59ac71fcb83f38db9288edeaa66ab637161fab5926435719726bd8f` |
| source-data.zip | `87bbd5fd2b0c1bc4576fa08d6fe0562c7352f98ec455b7652cf2cb098ff5dd9e` |
| figure-data.zip | `f87a6caf345f142c931b80541ff4dee2502ff1dbfb596f84a9d92ead43a68bf4` |
