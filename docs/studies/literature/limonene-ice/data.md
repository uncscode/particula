# Replay the limonene chamber comparison

The [study](index.md) compares the number of particles crossing an optical threshold with the response of a simulated population. Start with the [short example](counts.py) to check the first mean, the five-second change and the two later intervals. The example also checks the 41 paths on each date. It reads saved counts and requires only Python and Polars.

## Redraw the figures without running the chamber

Install the `data` extra in a checkout containing this study. The [figure tables](../../../../website/public/study-data/limonene-ice/figure-data.zip) supply every plotted value. The [renderer](../../../../studies/limonene-ice/replot.py) uses no network or GPU. From the repository root run

```bash
python studies/limonene-ice/replot.py
```

| Figure archive member | What to read |
| --- | --- |
| `timing.csv` | Unix seconds in UTC, observed large particles/cm³, simulations at 512 and 1,024 steps and four regression estimates. The TOC uses the first six rows of `observed` and `mean_1024`. The three panels add `history`. |
| `blocks.csv` | Day of February, missing-size treatment, block width in seconds, model, zero-based block, test and training sample sizes and sum of absolute errors. Divide the sum of errors by the sum of test sizes within a comparison. |
| `seeds.csv` | Prescribed sulfate supply ratio, parent assumption and corrected median particles/cm³ downstream of the selector. The `size` rows represent separate organic particles. |
| `spatial.csv` | UTC seconds, day of February 2024, measured particles/cm³, size completeness and ice labels, the three physical predictions and two exposure fits in particles/cm³. The upper panels span −18 to +22 s around 16:19:58 and 16:37:02 UTC respectively. |
| `lanes.csv` | Day, sensor layout, position from C4 (0) to C5 (1) and four endpoint counts/cm³. Subtract `first` from `last` for the lower panels. The second pair spans 16:25:07–17 and 16:38:11–20 UTC respectively. |
| `grid.csv` | Mean and maximum absolute differences from the spatial calculation in particles/cm³ for each resolution or seed check. |

## Recover the measurements

The [Rapp et al. archive](https://doi.org/10.5281/zenodo.24511465) supplies the 24 November 2026 analysis for [Figure 3](https://acp.copernicus.org/articles/26/16957/2026/). We selected, aligned and summarized the authors’ records under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [source tables](../../../../website/public/study-data/limonene-ice/source-data.zip) include those extracts and the model inputs. The large original `Data - All.zip` is optional.

1. Select ramp 1, nominal −45 °C, from `MARKDOWN/data/MERGE_20240223.csv` and `MERGE_20240228.csv`. Round SPIN import times to the nearest second and add five hours to local winter time to match the merged UTC timestamps. Check that all 19 channel counts agree after multiplying the merged concentrations by flow in L/min divided by 0.06.
2. In each dated CSV, `small` sums bins 2–7 and `large` sums bins 8–20. Calculate large particles/cm³ as `large × 0.06 / flow − bg`. The background is in particles/cm³. The `extra` column subtracts underflow and all saved sizes from total pulses. A busy second could have more than 2,048 pulses. The phase label comes from the archived classifier. The column `n100` gives dry particles/cm³ above 100 nm.
3. Average warm sensors W0–W14 and cold sensors C3, C4 and C7 separately in °C. Interpolate ice vapor pressures and temperatures separately using the recorded centerline fraction toward the cold wall. Divide interpolated pressure by equilibrium ice pressure at the interpolated temperature to get `s`. We used [Murphy and Koop (2005)](https://doi.org/10.1256/qj.04.94). The `up` flag ends at the peak of the original saturation trace. The `valid` flag excludes filter periods, reverse flow alarms and error codes.
4. The dated extracts extend from 20 seconds before the first eligible sample through the last on the rising ramp. The [timing tests](methods.md) specify the saturation range and exclusions. The first eleven timestamps in `settings.json` select the onset window. In the full ramp, sort ice-labeled records by the original saturation, apply the centered eleven-point median to the ratio of corrected large counts to dry counts above 100 nm and keep values at or above 0.5%. Discard the first nine qualifying centers. If more than 100 remain, select the lowest recalculated saturation. The archived onset at 16:20:56 UTC is the seventh sample in clock order. Its saturation ratio is 1.371368. For the authors’ onset rule, consult their R analysis and `MARKDOWN/data/F03.csv` in the full archive.

### Check the second with a missing size

At 16:20:00 UTC on 23 February, the [timing figure](index.md#matching-the-first-mean-misses-the-later-drop) includes a reading that the [complete-record test](methods.md#separate-wall-readings-improve-predictions-within-each-rising-ramp) excludes. Find `sec` = 1708705200 in `20240223.csv` from the source tables and `timing.csv` from the figure tables.

The sample flow of 0.846229 L/min gives 0.846229 × 1,000 / 60 = 14.10 cm³ in one second. With zero background, the 667 large pulses divided by the unrounded volume give 47.29 particles/cm³, the plotted `observed` value. The source row also has `extra` = 1. If that pulse belonged above 2.5 µm, the count would be 47.36 particles/cm³. Both values precede the 1.4 correction. The missing size therefore changes the possible concentration by only 0.07 particles/cm³ here.

## Run the diagnostics and the chamber

The [regression script](../../../../studies/limonene-ice/diagnose.py) refits the timing diagnostics on CPU and checks the saved values. The [chamber script](../../../../studies/limonene-ice/chamber.py) also needs the `gpu` extra and CUDA. These commands use `source-data.zip` and `figure-data.zip`.

```bash
python studies/limonene-ice/diagnose.py
python studies/limonene-ice/chamber.py
```

We used Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 1.36.1, Matplotlib 3.10.7 and Warp 1.11.1. The original simulation used [Particula 0.5.0 at 7f42fb97](https://github.com/uncscode/particula/tree/7f42fb97be5f95475838896c985c14348a95779f). The packaged replay took 81 seconds on a GeForce RTX 5060 with CUDA 12.9 at [feff9a07](https://github.com/uncscode/particula/tree/feff9a07ba4b4da691d4f8cf8518be11818699de). It checks the vapor budget and compares concentrations with the saved calculations to within 0.00001 particles/cm³.

The replay starts from the fitted population and prescribed reactor outputs. Repeating the initial parameter search or reactor calculation would require additional inputs and code. The first six measurements constrained the mean count and optical size distribution. The selected fit is one of several possible descriptions. The following inputs connect the dry aerosol to the detected particles.

- **Particles.** The `particles.csv` rows give initial radii in meters, number weights and sampling phases for 16 dry size groups and eight subdivisions per group. Their weights sum to one. We assigned 53.97 susceptible particles/cm³ to this distribution.
- **Exposure.** The settings file gives timestamps, random stream indices, initial sample widths as fractions of the chamber gap and model parameters. For each detection time we use wall readings from 18 to 2 seconds before detection. For each sampled second a scrambled Sobol sequence with seed 9003 supplied 1,024 streams. The nominal transit is 9.75 seconds. Each stream shares a finite vapor supply across sizes.
- **Ice growth.** After a 3.45-second delay, the assumed initiation rate per second is `2.093 × exp((S − 1.38) / 0.025)`. Here S includes a fitted shift of −0.031 and vapor depletion. Compact ice must overcome the curvature barrier. Particula supplies thermal conductivity, the Kelvin length and the latent heat correction. The calculation uses 917 kg/m³ for ice density and 0.109 J/m² for surface energy.
- **Detection.** We multiplied the ice diameter by 1.069 and applied a lognormal response with log standard deviation 0.268 at 2.5 µm. These are fitted optical parameters. The model follows ice only. The detector also sees particles that take up water.
- **Seed experiment.** The `feeds.csv` file supplies six hypothetical inlet populations. The sulfate case fixes susceptibility per seed. The organic case holds activity by size fixed as the seeds compete for condensable material. Each row gives the preselection concentration for the whole case, the group radius and the fraction of that concentration transmitted in the group. The selector uses a 280 nm midpoint, geometric width 1.2 and 1% bypass. The replay takes the median over the eleven onset samples and multiplies by 1.4. The fractions already include selection.

## Replay the spatial comparison on CUDA

The [spatial script](../../../../studies/limonene-ice/spatial.py) uses all three downloads. The [wall records](../../../../website/public/study-data/limonene-ice/walls.zip) contain three tables per date. They extend the comparison to both ramp directions. Run the following command from the repository root with the same dependencies as the chamber script.

```bash
python studies/limonene-ice/spatial.py
```

The replay took 112 seconds on a GeForce RTX 5060. It checks 2,079 detector times, 328 paths across four layouts and six numerical comparisons. The saved values use the same implementation and input tables as this command.

- **Wall histories.** `wall23.csv` and `wall28.csv` retain the 20 s before each detector reading and the reading itself. We recovered all 16 cold and 16 warm thermocouples from the SPIN imports. The columns give UTC seconds, centerline fraction, width in mm, total flow in L/min, evaporation wall temperatures, recalculated saturation, recorded sample temperature and wall temperatures in °C. We keep the forcing through gaps in the detector record.
- **Optical counts.** The two `counts` tables give large pulses, sample flow in L/min, missing sizes, ice classification, ramp direction and the random stream index. We used the same quality flags and saturation range as the timing tests. Background was zero. The errors exclude incomplete records. The figure retains 16:20:00 on 23 February but omits the one pulse whose size was missing.
- **Seed supply.** The two `seed` tables give 16 representative dry radii in meters, number weights and the total 240–400 nm stock in particles/cm³, repeated on each row. We scaled the fitted 53.97 susceptible particles/cm³ by the stock ratio 9,150/8,260 on 28 February, giving 59.78. Each size has two activation phases.

### Where the wall readings enter the calculation

We approximated the [published layout](https://amt.copernicus.org/articles/9/2781/2016/amt-9-2781-2016.pdf#page=3) with rows 15, 23, …, 95 cm from the entrance. The two tracks use sensor indices 0–1–3–4–6–7–9–10–12–13–15 and 0–2–3–5–6–8–9–11–12–14–15 on each plate. We place paired sensors at one-quarter and three-quarters of the width. Temperatures vary linearly between readings in space and time and stay at the nearest reading beyond the outer sensors. The main run samples the full width uniformly and keeps each stream at its assigned position across the width. The 41 fixed paths span the interval between paired sensors. The alternative layouts move all rows 4 cm earlier or later or mirror the warm plate. The shaded range is a sensitivity test.

For each moving stream, we solved diffusion across an 8 mm gap with time-varying wall temperatures and equilibrium vapor pressures over ice. We started from linear profiles, then evolved eight sine modes of the deviation from those profiles. The assumed heat and vapor diffusivities are 1.45 × 10⁻⁵ and 1.70 × 10⁻⁵ m²/s respectively. Particles in a stream share the local vapor deficit from ice growth. In the evaporation section we allow no new freezing and relax that deficit over 0.38 s. The calculation checks airborne ice against vapor removed and replenished. It omits wall deposition, lateral mixing and feedback of particle growth on gas temperature.

The uniform cold-spot control uses C3, C4 and C7 with W0–W14. The area control integrates the interpolated temperature on each plate before computing equilibrium vapor pressure. Both controls retain the time dependence. These comparisons add gas diffusion, measured flow and downstream growth to the first chamber calculation, so their reference counts differ slightly from the first figure.

We scaled the 9.75 s growth and 2 s downstream durations by 9.1 L/min divided by total flow at detection. Growth transit times have a 12% lognormal spread, clipped to 0.7–1.3 times the mean. We use the recorded centerline, the reported width 18 s before detection divided by 10 mm and a Gaussian position spread of 0.02 of the gap. The spatial model prescribes the flow paths. It does not solve the velocity field.

### How the fits and numerical checks work

The exposure fits scale the uniform cold-spot count by a logistic fraction. We averaged each predictor over 2–4, 6–8 and 10–12 s before detection. One fit used saturation and recorded sample temperature. The other added C3, C4 and C7. We standardized the predictors on the training data, divided count residuals by 50 particles/cm³ and minimized their sum of squares plus the sum of squared slopes. The intercept was free. The [timing tests](methods.md) specify which ramps were withheld.

We used 256 scrambled Sobol streams, 256 growth steps and 64 downstream steps with seed 9003. Halving streams, steps, activation phases and diffusion modes changed counts by at most 0.51 particles/cm³. Repeating with seed 3456 changed them by at most 0.29. Doubling streams, steps and phases at the eight event endpoints changed the width-averaged predictions by less than 0.11 particles/cm³. These differences measure numerical sensitivity under the assumed geometry.

## Check file identity

SHA-256 values apply to the three downloads and to the uncompressed original members.

| File | SHA-256 |
| --- | --- |
| `figure-data.zip` | `f67d0d324f9e23b38ce3d2530550f68c8747f1e88913b482aa124dd5a9adf253` |
| `walls.zip` | `1a3d481bcf7f00cbbdcc5e4a113e54a7c808b84dc2d2e9f9b747b0cc42dbe46d` |
| `source-data.zip` | `580056f8b5b1ec126b2a8e82cfbfa8c3c027a7a2fed73a3489421ff0ee7e1ba2` |
| `MARKDOWN/data/F03.csv` | `4d6c629fc52c6b00d88acfb00bf48f8268d8236f1b2ec46183252795a45c6bc7` |
| `MARKDOWN/data/MERGE_20240223.csv` | `4039c6844b2930e3e7ce79a2d91debc3e65bbccc7968f4e7019d15f9af28c6d3` |
| `MARKDOWN/data/MERGE_20240228.csv` | `ed73fd62fb76844edeb10059ce223d0e8a800fea90fed6f63f54d1e2b7483db8` |
| `SPIN/import/20240223/SPIN001_20240223070903.csv` | `4fa1af08cb2c8ddf43416297fc47ad49714cdbd24973debf835533b53bd3fb32` |
| `SPIN/import/20240228/SPIN001_20240228071005.csv` | `f05c9f014edc42ea313f7673e9f78db00f1a03ecedc20932bd5cdcd6ed2a0193` |
