# Reproduce the droplet screening tests

[The study](index.md) asks whether a predicted increase can hide a large simulated droplet loss.
You can repeat the published ridge comparison from the authors’ archive, rescore all 967 paired changes offline, and run a separate two-mode parcel experiment.
The original 967 simulations are available as paired results.
The tables omit the incoming class inventories needed to integrate those histories again.

Run the commands below from the repository root with Particula 0.5.0 and its data dependencies.
The reference environment used Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, and Matplotlib 3.10.7.
Use Polars for tables and a single BLAS thread for the CPU parcel runs.

## The published comparison uses equilibrium activation

Download Silva et al.’s [activationEmulators-main.zip](https://zenodo.org/records/4319145/files/activationEmulators-main.zip?download=1) from [Zenodo record 4319145](https://doi.org/10.5281/zenodo.4319145) (CC BY 4.0).
The [ridge calculation](../../../../studies/silva-emulator/ridge.py) verifies SHA-256 `23414f6cf159e2275c33b5613fff5415865fbcec289be582d985c158e12cd5d8` before reading `parcelOutput250BinsWithTwomey_111920.csv`.

```bash
python studies/silva-emulator/ridge.py activationEmulators-main.zip
```

Following the archived `trainRidge.R`, use rows 1–14,000 for training, reserve 14,001–16,000 for validation, and score 16,001–19,999 in file order.
Use the eight predictors from log number through accommodation coefficient, standardize on training rows, and leave the intercept unpenalized.
Following Table 2, the penalty on squared coefficients is `10^(-1.9)` for ordinary ridge and 0.01 for both guided fits, with mean squared residuals.
For guided fits, add the scheme’s fraction and peak as predictors, fit the fraction residual, and add the baseline back without clipping.
Expect mean squared errors of 0.04621 for ordinary ridge, 0.04292 with Twomey guidance, and 0.00426 with ARG guidance.
In the archived `silva.csv`, the low-activation column averages absolute error over reference fractions below 0.1. Multiply by 100 for percentage points.

## The local screen uses wet diameter at a fixed height

The [figure archive](../../../../website/public/study-data/silva-emulator/figure-data.zip) has SHA-256 `079118c5aafb1d36ca7993f23497dc4ff3686d10964a7943fcb7b75cfecd5d22`.
The [checks](../../../../studies/silva-emulator/check.py) refit the local models from saved predictors.
The [worked example](screen.py) varies the loss threshold, matches uptake settings, and tests rounding, and the [renderer](../../../../studies/silva-emulator/replot.py) reads the paired results directly.

```bash
python studies/silva-emulator/check.py
python docs/studies/literature/silva-emulator/screen.py
python studies/silva-emulator/replot.py
```

The original CPU calculations used Particula revision `1262e586bec125cd5dc52ba8dcba5dabb28fd309`.
The 128 training parcels started at 288.15 K, 950 hPa, and 99% relative humidity.
A Latin hypercube (seed 2301) sampled log-uniform ranges of 5,000–25,000 particles/cm³, 65–195 nm median dry diameter, geometric standard deviation 1.35–2.0925, hygroscopicity κ of 0.16–0.64, and ascent speed 0.45–2.7 m/s.
Each lognormal mode used 160 classes.

In `training.csv`, the first five columns give natural log number per cm³, number-weighted mean and standard deviation of log dry diameter in nm, log volume-weighted κ, and log speed in m/s.
The target is local wet count divided by initial number concentration.
The guided fit adds the fraction above a dilute κ-Köhler activation cutoff and the assumed peak as a fraction.
For speed w in m/s and initial number N per cm³, the peak fraction is `0.0008 × √w × (N / 15000)^(-0.4)`.
Fit the residual from that equilibrium fraction with a penalty of 0.01 for both local regressions.
Clip both local predictions to [0, 1] before multiplying by initial number concentration.

The first 683 rows of `cases.csv` align with `features.csv` in design order.
The latter contains treatment predictors and two control predictions in droplets/cm³ reconstructed by subtracting the saved paired changes from refitted treatment predictions.
Each of the 11 speeds gives consistent controls across treatments.
This checks the treatment fits and matching within speed. The later block supplies saved predictions only.

| Table | Reading the rows |
|---|---|
| `cases.csv` | The block, nitrate dose (µg per initial m³), speed (m/s), priority diameter (nm, zero means largest first), and redistribution weight identify each case. The remaining columns give treatment minus sulfate control in cm⁻³. CCN use initial volume. Wet counts use expanded volume at 100 m. |
| `cases.csv` predictions | Reference uses 513 classes. Ordinary and guided are local regressions. The three parcel columns use 33, 65, or 129 classes. Blank cells mark resolutions omitted after selection. |
| `pair.csv` and `boundary.csv` | At 2.2 m/s and weight 0.25, compare priorities of 120 and 160 nm at nominal doses of 7.025 and 14.05 µg/m³, respectively. CCN are absolute. Wet, guided, and wet3 are paired changes at 2, 2, and 3 µm. |

To trace one missed loss in `cases.csv`, select `block = onset`, a dose rounded to 14.05 µg/m³, `speed = 2.2`, `center = 160` and `weight = 0.25`.
The treatment added 31.4 CCN per initial cm³ while `reference` fell by 145.6 droplets per local cm³.
That pair passes both tests for a large loss.

Now compare each prediction with zero.
The guided regression predicted a gain of 251.7 droplets/cm³ and would skip the case.
The 65-class parcel predicted a loss of 233.2 droplets/cm³ and would request a detailed run.
Use the 100 droplets/cm³ cutoff to classify the reference loss. Even a small predicted decrease triggers a detailed run.

Within a dose and uptake setting, the calculation exchanged equal volumes of ammonium nitrate and organic material while holding the dry spectrum fixed.
It filled available volume in order of log-distance to the priority diameter, then interpolated toward that allocation with the stated weight.
The control contained added sulfate alone.
The first 660 cases cover three doses, five priorities, four weights, and 11 speeds from 0.8 to 2.2 m/s.
Earlier uptake used one-quarter of the original efficiency setting.
Of the 284 later cases, 197 used 14.05 µg/m³ and 87 used 7.025 µg/m³.
These cases share controls and cannot estimate a field error rate.

## Matching separates case selection from changes in the outcome

Match the last 284 rows to designs in the first 660 rows.
Exclude the 23 earlier-uptake development cases from this comparison.
Match dose rounded to 0.001 µg/m³, speed, priority diameter, and weight one to one.
The rounding removes differences below 0.000001 µg/m³ in the realized doses.
Of the 284 pairs, 58 met the large-loss criterion twice, 29 only at saturation onset, five only with earlier uptake, and 192 neither time.
Because efficiency changed too, this comparison cannot isolate the effect of onset time.

For the separate precision check, use all 683 development cases and all 284 later cases.
Round the 65-class treatment-minus-control change once, after subtraction, to one decimal place.
Compare strict negativity with a rule that also accepts zero.
The reference change and CCN criterion always use the stored precision.
These retrospective checks reuse the original simulations and supply no independent validation.

## A size refinement can move a case across the threshold

For the 14.05 µg/m³ case with priority at 120 nm, the 513-class change was −116.6 droplets/cm³.
Merging neighbors in pairs gave −116.6 with the first pairing and −58.3 with the pairing shifted one class.
Splitting each class equally at ±0.6% dry volume gave −87.5.
The four methods appear as fine, coarse, offset, and split.
The refinement runs sampled every 0.05 m instead of 0.1 m. Radau selected its own internal steps.
The 65-class screen grouped eight adjacent classes at a time and ended at 100 m.
The reference continued to 200 m, so the recorded costs would compare different ascent depths.

## Run a separate population from its initial conditions

The [two-mode simulation](../../../../studies/silva-emulator/transfer.py) constructs new dry spectra and integrates both treatments to the same height.
It uses the internal Particula CPU equations with a vector of κ values and a study-specific equilibrium initialization.
The public single-κ interface and GPU paths do not enter this calculation.

```bash
OPENBLAS_NUM_THREADS=1 python studies/silva-emulator/transfer.py
```

Start at the training temperature, pressure, and humidity with 6,000 particles/cm³ centered at 95 nm and 1,800 at 210 nm.
Their geometric standard deviations are 1.35 and 1.45.
Integrate each mode over log-spaced bins from 10 to 1,800 nm and use geometric midpoints.
The control has κ = 0.40 throughout. Assign κ = 0.12 below 170 nm and 0.65 above or at that diameter in the treatment.
This changes bulk composition. It tests numerical grouping separately from the earlier redistribution experiment.

Compare the output with `transfer.csv` in the archive. Both changes are treatment minus control in cm⁻³.
The 65-class representation merges the 513-class spectrum. The other resolutions integrate the two modes anew.

| Classes | Change in CCN at 0.02% | Wet change at 1 m/s | Wet change at 2 m/s |
|---|---:|---:|---:|
| 65 | +59.6 | −550 | −1,661 |
| 129 | +54.0 | −404 | −1,558 |
| 257 | +55.8 | −396 | −1,601 |
| 513 | +56.7 | −430 | −1,623 |

All four grids resolve a large decrease at each speed.
The last refinement changes the wet count difference by 34 and 22 droplets/cm³.
The changes at 1 m/s do not approach the reference monotonically, so the table supports the sign more strongly than the precise magnitude.
The solver checks total water at the endpoint to within 10⁻⁹ kg per kg dry air.
The 16 CPU integrations take roughly two minutes on a single workstation thread.

## Test the same composition change on measured size spectra

The [measured-spectrum experiment](../../../../studies/silva-emulator/measured.py) uses four size distributions from two published campaigns.
Only the size inputs come from measurements. We impose the two-mode experiment’s κ contrast, temperature, pressure, humidity, and ascent speeds on each spectrum.
The two windows from each campaign share instruments and atmospheric history. Eight comparisons cannot establish an atmospheric miss rate.

Run the integrations from the checkout root. The script verifies both source ZIPs before reading them and writes one row per control–treatment pair and grid.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python studies/silva-emulator/measured.py > measured.csv
```

### The summit and aircraft records sample different particles

- **Mount Helmos.** Use the first and last warm windows in the [summit archive](../../../../website/public/study-data/helmos-activation/source-data.zip), starting at 01:53:30 UTC on 22 and 23 November 2021. Take the 40 dry mobility bin counts from `event0` and `event11` in `sizes.csv`. Set negatives to zero and normalize to the corresponding `Ntot_HAC_amb` in `forcing.csv`. We prescribe the ambient summit totals directly at the model starting pressure. The inlet can miss particles already inside droplets. We use the sampled population without reconstructing missing nuclei. [Foskinis et al. (2024)](https://doi.org/10.5194/acp-24-9827-2024) · [EnviDat 537](https://doi.org/10.16904/envidat.537) · [Summit processing](../helmos-activation/data.md)
- **Williams Flats.** Select the 7 August 2019 smoke transects 0 and 9, with median ages of 0.67 and 3.81 hours, from the [aircraft archive](../../../../website/public/study-data/williams-flats-smoke/replay.zip). Under `aging-chemistry/observations/`, multiply the 48 unheated optical bin enhancements per ppbv of excess CO in `segment-spectra.csv` by the corresponding excess CO in `bands.csv`. The bins already include their log widths. Convert standard counts to the starting parcel with the factor `(950 / 1013) × (273 / 288.15)`. Set the negative 613 nm enhancement in transect 9 to zero and rescale to preserve the signed total. We treat sulfate-equivalent optical diameters as dry diameters and omit the unmeasured small-particle tail. [NASA FIREX-AQ measurements](https://doi.org/10.5067/ASDC/FIREXAQ_Aerosol_AircraftInSitu_DC8_Data_1) · [Saide et al. (2022)](https://doi.org/10.1029/2022GL099175) · [Aircraft processing](../williams-flats-smoke/methods.md)

### Changing the grid tests the numerical decision

Place bin edges halfway between adjacent centers in log diameter and extend the end bins by half a spacing.
Spread each bin uniformly in log diameter, then integrate the resulting cumulative counts onto 513 equal log intervals.
This interpolation adds no measured size information.
Group every eight adjacent classes for the screen, keeping the last class separate and omitting empty groups.
Check number, dry volume, and hygroscopic volume before solving.
The 257-class check integrates the input spectrum again.
For the shifted check, move each internal 513-class edge upward by half a grid interval and hold both endpoints fixed.

We specified the four windows and two speeds before integrating.
Run the shifted check if the screen is within 10 droplets/cm³ of zero, either reference grid is within 50 of −100 droplets/cm³, or either grid suggests a loss above 100 that the sign screen might discard.
A large loss requires both a positive CCN change and a wet change below −100 droplets/cm³.
Flag disagreements between reference classifications for further checking.
The full-precision sign rule and the rule that keeps rounded zeros both use the predicted wet change alone.

The [measured-spectrum results](../../../../website/public/study-data/silva-emulator/measured.zip) contain `measured.csv` and attribution under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The ZIP’s SHA-256 is `dbdb1c9ff829b602f217907bcaa370f3fcf106bbecad50244c94fa7103339f8b`.
Keep this archive beside `figure-data.zip` for the offline check and redraw.
Each spectrum and speed (m/s) has a grouped screen, a 513-class reference, a 257-class check, and, where triggered, a shifted reference.
The field `total` gives starting particles/cm³. The `ccn` and `wet` columns give simulated treatment minus control at 0.02% supersaturation per initial cm³ and above 2 µm at 100 m per local cm³, respectively.

The `seconds` column times both integrations and any grouping, excluding file reads and common regridding.
For the direct estimate, sum the eight reference pairs.
For screening, add all eight screen times to the reference times of the four retained pairs.
The validation run executed all 26 pairs, including the 257-class checks and two shifted grids, in about nine minutes of solver and grouping time.
Timing depends on the host and its workload.

Both shifted checks used the 22 November spectrum. At 1 and 2 m/s the shifted changes were −62.5 and −72.5 droplets/cm³, respectively, compared with −62.3 and −69.8 on the original grid.
The 257-class grid preserved all eight signs, though its prediction for the younger smoke at 2 m/s differed from the 513-class result by 192 droplets/cm³.
None of these refinements moved a case across the large-loss cutoff.
