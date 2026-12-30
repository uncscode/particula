# Reconstruct the two cloud ascents

The [second-cloud comparison](index.md) depends on the sampling height and droplet definition. To check the signs, subtract the sulfate row from each nitrate row at the same updraft. The compact archive contains the actual counts before rounding. Repeating the water and salt calculations requires only the published numbers and assumptions below.

## Redraw the figures offline

Use the checkout containing this study with the Particula data dependencies. The [plot script](../../../../studies/yao-activation/replot.py) reads the [compressed tables](../../../../website/public/study-data/yao-activation/figure-data.zip) directly. Run from the repository root.

```bash
export PYTHONPATH="$PWD"
python studies/yao-activation/replot.py
python docs/studies/literature/yao-activation/compare.py
```

The first command after setup writes the gallery SVG, height comparison and counter plot under `docs/images/yao-activation/`. The example prints the height contrasts, the wet size bands and the counter gaps at three retained doses. The table archive has SHA-256 `4a36f4c15847cd7a5358fbdaecbcc1df1b03a3960bb4053a7a40823db6d58348`.

## Repeat the CPU calculation in an empty directory

The [parcel script](../../../../studies/yao-activation/simulate.py) uses Particula’s internal CPU reference equations with a hygroscopicity parameter (κ) for each class. The public parcel interface takes a scalar κ. Use the study checkout with library code from [5c0f173](https://github.com/uncscode/particula/tree/5c0f1736b93735bb997ed4cf3eba86d7307ab5f4). We used Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0 and Matplotlib 3.10.7. Allow about 12 minutes on one CPU thread. The calculation is deterministic.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1
mkdir yao-replay
(cd yao-replay && python ../studies/yao-activation/simulate.py)
unzip -p yao-replay/figure-data.zip responses.csv
unzip -p yao-replay/figure-data.zip retention.csv
```

Compare numerical columns across platforms, since integrator and rounding differences can move a whole size class across a threshold. The script checks particle water plus vapor to within 10⁻⁹ kg/kg of dry air in each closed integration, gas depletion during capture and the two added ion masses after allocation. The reset between clouds exchanges heat and water with the surroundings.

## Which values came from the paper?

We transcribed numerical statements from [Yao et al. (2021), section 3 and Figures 4 and 11](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2021JD034992). These are published simulations. The abstract and Figure 11 discussion give 25 CCN/cm³ before the first cloud and 547 afterward at 0.02%. The conclusion gives 30 before processing. We used 25, a gain of 522/cm³ or 3.41 percentage points of the 15,295 particles/cm³ entering the cloud.

The starting dry population is one lognormal mode with κ = 0.30. We chose a geometric standard deviation of 1.57 to approximate the published 2,011/cm³ above 2 µm at peak supersaturation. A median of 132.81 nm puts 25/cm³ above the 500.5 nm equilibrium cutoff. We divided the distribution into 513 weighted classes, splitting at that cutoff and integrating the normal probability between bounds. The [Illinois V2 archive](https://doi.org/10.13012/B2IDB-8367769_V2) would allow a check against the original particle population. We did not use its trajectories or digitize any figures.

The water reference starts at 288.15 K, 95 kPa and 99% relative humidity in 1 m³ of air. Ascent at 1 m/s, a hold and descent at 1 m/s each last ten minutes, with two-second transitions. Particula solves for temperature and pressure. Yao prescribed cooling. Peak liquid water reached 1.209 versus 1.23 g/kg and cooling reached 2.92 versus 2.50 K. The 0.125 s output grid placed the supersaturation maximum at 32.625 s. To mimic the archive cadence, take every 480th sample starting at time zero and locate the maximum again. The sampled peak drops from 0.0994% to 0.0818% while the wet count there increases by 1,188/cm³. Both counts use the expanded air volume at the selected time. The columns `minute_time`, `minute_peak` and `minute_count` give the coarser result in s, percent and cm⁻³.

## How did nitrate change the second cloud?

The sulfate increase from 5.16 to 20.23 µg/m³ sets a 15.07 µg/m³ addition. We divided it among classes in proportion to their integrated liquid water while wet diameter exceeded 2 µm in the common reference. This allocation stays fixed during the nitrate test.

The early nitrate rise from 9.3 to 37.4 µg/m³ sets a hypothetical gas supply of 28.1 µg/m³ as nitrate. For the main pair we assumed full retention and enough ammonia for neutral ammonium salts. The nitrate requires 8.17 µg/m³ of ammonium and sulfate another 5.66. Together they require 13.83 µg/m³, well above the reported early increase of 5.1 µg/m³. The changes span different stages of the cloud. The nitrate rise alone cannot establish the retained dose.

Nitric acid reaches particles containing more than 5 × 10⁻¹⁶ kg of liquid water. For each class the sink frequency is 4π times wet radius, gas diffusivity and number per expanded cubic metre. We scaled the [Tang et al. (2014)](https://acp.copernicus.org/articles/14/9233/2014/) value of 87 Torr cm²/s by the temperature ratio to 296 K raised to 1.75 and divided by pressure after unit conversion. We integrated gas depletion exponentially with trapezoidal weights across four subintervals per exchange. The quarter-rate case tests extra resistance. We normalize the captured amounts to a common dose after verifying that the remaining gas accounts for less than 0.000001 µg/m³.

Each feedback update preserves liquid volume while adding ammonium nitrate to the dry core. We added dry volumes and volume-weighted κ using densities of 1,720 and 1,770 kg/m³ and κ of 0.67 and 0.61 for ammonium nitrate and ammonium sulfate, respectively. The nitrate calculation stops after 100 m. We prescribe the residue, restore the starting air conditions and disable further gas uptake. The calculation omits partitioning during descent, entrainment, collisions and particle losses.

## What changes when nitrate escapes?

For each first-cloud history, retain 10%, 50% or 100% of the ammonium nitrate added to every class. The corresponding nitrate doses are 2.81, 14.05 and 28.1 µg per initial m³. Remove the accompanying ammonium in the same molar proportion. Hold the sulfate and the original seed fixed. Gas released on drying stays out of the next ascent. Recompute dry volume, κ, equilibrium counts and growth at 1.8 m/s. Every comparison here uses 0.125 s exchange intervals during uptake. Only the full-dose numerical check uses 0.0625 s.

The fractions are sensitivity tests. They preserve each history’s allocation across sizes and cannot represent preferential losses from particular sizes. [Schneider et al. (2017)](https://acp.copernicus.org/articles/17/1571/2017/) observed nitrate and ammonium enrichment in cloud residues and discussed reversible uptake. Their measurements do not specify how much of this plume’s nitrate survived.

## Read the three tables

To check the [feedback bars](index.md#when-uptake-began-at-saturation-the-same-nitrate-reached-different-particles), select `w = 1.8` in `responses.csv` before choosing the `sulfate` row. The file also includes a sulfate ascent at 1 m/s. Subtract the matching sulfate count from `feedback` in each column, keeping the full precision until the final step.

| Wet diameter above 2 µm | Sulfate (cm⁻³) | Feedback (cm⁻³) | Difference (cm⁻³) |
| --- | ---: | ---: | ---: |
| 100 m (`nd`) | 3,736.0155 | 3,319.0906 | −416.92 |
| 200 m (`ndend`) | 3,463.7663 | 3,286.4970 | −177.27 |

At 200 m the difference rounds to −177 cm⁻³. Subtracting the whole numbers in the report would give −178. Using `npk` instead would compare two different peak heights and answer a different question.

- `cycle.csv` records the reference grid, updraft (m/s), temperature (K), timing (s), peak supersaturation (%), wet peak count (cm⁻³), maximum liquid water (g/kg), cooling (K), return humidity (%) and water error (kg/kg).
- `responses.csv` has one row per case and second speed `w` (m/s). Compare `untreated`, `sulfate` and `entry` at 1 m/s. At 1.8 m/s compare `fixed` and `feedback` against `sulfate`. Both start uptake at saturation. The `slow` case quarters the feedback transfer rate and `refined` halves its 0.125 s exchange step.
- `retention.csv` repeats the same fields for `fixed`, `feedback` and `slow` after partial retention. Select rows by case, speed and retained nitrate mass.
- Ion columns and `outside` use µg per initial m³. The latter counts added nitrate on classes at or below 2 µm in the reference at 100 m. The `c` columns give equilibrium CCN/cm³ at the indicated percent supersaturation. For each feedback rate, subtract its count at 0.084% from fixed growth at 0.076%. Equal absolute count uncertainties on both sides close a positive gap when their half-width reaches half the gap. For overlapping ranges the example reports the negative width of their intersection. The 0.019% and 0.021% columns bracket the low setting in the same way. The interval test lets the two settings drift independently between runs. A common calibration error would shift them together.
- `first_peak_count` and `npk` give wet counts above 2 µm at the first and second supersaturation peaks. The second peak is `smax` (%) at `zp` (m). Wet counts `nd` and `ndend` use 100 and 200 m. The matching `crit` and `critend` counts select the descending side of each κ-Köhler curve at local temperature. All use cm⁻³ of expanded air.
- At 100 m, `n3` and `n5` raise the cutoff to 3 and 5 µm. Subtract `n3` from `nd` within each row to count particles above 2 µm and at most 3 µm. Other diagnostics give parcel volume `v` (m³), liquid water `q` (g/kg), effective radius `re` (µm) above 2 µm and water errors (kg/kg).
