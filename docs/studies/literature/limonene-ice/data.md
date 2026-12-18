# Replay the limonene chamber comparison

The [study](index.md) compares the number of particles crossing an optical threshold with the response of a simulated population. Start with the [short example](counts.py) to check the first mean, the five-second change and the two later intervals. It reads saved counts and requires only Python and Polars.

## Redraw both figures without running the chamber

Install the `data` extra in a checkout containing this study. The [figure tables](../../../../website/public/study-data/limonene-ice/figure-data.zip) supply every plotted value. The [renderer](../../../../studies/limonene-ice/replot.py) uses no network or GPU. From the repository root run

```bash
python studies/limonene-ice/replot.py
```

| Figure archive member | What to read |
| --- | --- |
| `timing.csv` | Unix seconds in UTC, observed large particles/cm³, simulations at 512 and 1,024 steps and four regression estimates. The TOC uses the first six rows of `observed` and `mean_1024`. The three panels add `history`. |
| `blocks.csv` | Day of February, missing-size treatment, block width in seconds, model, zero-based block, test and training sample sizes and sum of absolute errors. Divide the sum of errors by the sum of test sizes within a comparison. |
| `seeds.csv` | Prescribed sulfate supply ratio, parent assumption and corrected median particles/cm³ downstream of the selector. The `size` rows represent separate organic particles. |

## Recover the measurements

The [Rapp et al. archive](https://doi.org/10.5281/zenodo.24511465) supplies the 24 November 2026 analysis for [Figure 3](https://acp.copernicus.org/articles/26/16957/2026/). We selected, aligned and summarized the authors’ records under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [source tables](../../../../website/public/study-data/limonene-ice/source-data.zip) include those extracts and the model inputs. The large original `Data - All.zip` is optional.

1. Select ramp 1, nominal −45 °C, from `MARKDOWN/data/MERGE_20240223.csv` and `MERGE_20240228.csv`. Round SPIN import times to the nearest second and add five hours to local winter time to match the merged UTC timestamps. Check that all 19 channel counts agree after multiplying the merged concentrations by flow in L/min divided by 0.06.
2. In each dated CSV, `small` sums bins 2–7 and `large` sums bins 8–20. Calculate large particles/cm³ as `large × 0.06 / flow − bg`. The background is in particles/cm³. The `extra` column subtracts underflow and all saved sizes from total pulses. A busy second could have more than 2,048 pulses. The phase label comes from the archived classifier. The column `n100` gives dry particles/cm³ above 100 nm.
3. Average warm sensors W0–W14 and cold sensors C3, C4 and C7 separately in °C. Interpolate ice vapor pressures and temperatures separately using the recorded centerline fraction toward the cold wall. Divide interpolated pressure by equilibrium ice pressure at the interpolated temperature to get `s`. We used [Murphy and Koop (2005)](https://doi.org/10.1256/qj.04.94). The `up` flag ends at the peak of the original saturation trace. The `valid` flag excludes filter periods, reverse flow alarms and error codes.
4. The dated extracts extend from 20 seconds before the first eligible sample through the last on the rising ramp. The [timing tests](methods.md) specify the saturation range and exclusions. The first eleven timestamps in `settings.json` select the onset window. In the full ramp, sort ice-labeled records by the original saturation, apply the centered eleven-point median to the ratio of corrected large counts to dry counts above 100 nm and keep values at or above 0.5%. Discard the first nine qualifying centers. If more than 100 remain, select the lowest recalculated saturation. The archived onset at 16:20:56 UTC is the seventh sample in clock order. Its saturation ratio is 1.371368. For the authors’ onset rule, consult their R analysis and `MARKDOWN/data/F03.csv` in the full archive.

## Run the diagnostics and the chamber

The [regression script](../../../../studies/limonene-ice/diagnose.py) refits the timing diagnostics on CPU and checks the saved values. The [chamber script](../../../../studies/limonene-ice/chamber.py) also needs the `gpu` extra and CUDA. Both commands start from the two shipped archives.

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

## Check file identity

SHA-256 values apply to the two downloads and to the uncompressed original members.

| File | SHA-256 |
| --- | --- |
| `figure-data.zip` | `dca4c7763fe399f5614b78abec9954c57e870999a9ac50ea2494309eb0cf6921` |
| `source-data.zip` | `580056f8b5b1ec126b2a8e82cfbfa8c3c027a7a2fed73a3489421ff0ee7e1ba2` |
| `MARKDOWN/data/F03.csv` | `4d6c629fc52c6b00d88acfb00bf48f8268d8236f1b2ec46183252795a45c6bc7` |
| `MARKDOWN/data/MERGE_20240223.csv` | `4039c6844b2930e3e7ce79a2d91debc3e65bbccc7968f4e7019d15f9af28c6d3` |
| `MARKDOWN/data/MERGE_20240228.csv` | `ed73fd62fb76844edeb10059ce223d0e8a800fea90fed6f63f54d1e2b7483db8` |
| `SPIN/import/20240223/SPIN001_20240223070903.csv` | `4fa1af08cb2c8ddf43416297fc47ad49714cdbd24973debf835533b53bd3fb32` |
| `SPIN/import/20240228/SPIN001_20240228071005.csv` | `f05c9f014edc42ea313f7673e9f78db00f1a03ecedc20932bd5cdcd6ed2a0193` |
