---
description: Reconstruct the measured size and tracer figures, model the chase probe, and refit the ice inventories from the downloadable FT5 data and source.
---

# Reproduce the FT5 ice and water budgets

The two refined reconstructions can be checked on a CPU. Multiplying each member parcel’s frozen-water mass by its source fraction and summing gives **7.54 and 41.11 kg of ice per kg equivalent H₂**. Both solutions match the reported apparent ice emission index and indicated diameter, the nearby passage’s tracer excess and a common model histogram. The download contains the physical-member weights and channel counts needed to check this first result, together with the measured inputs and plot data for the rest of the study. [Download study data](../../../../website/public/study-data/braun-contrail-water/study.zip) · [Run the budget check and download its source](check_budget.py) · [What the measurements establish](index.md)

## Replot the physical size distributions and apparent spectrum

For both commands, download the ZIP from the [worked budget check](check_budget.py) and extract it. Run the commands from the folder containing `example.py`, `study.zip` and `replay/`. Leave the inner `study.zip` compressed. If you see folders such as `spectra/` and `tracer/` but no launcher, you have the data archive alone.

```sh
python example.py
python replay/replay.py figures --output braun-results
```

The first command uses the Python standard library. To check its output by hand, open the tables in `pulse/optics/` inside `study.zip`. Select `equal native channels` in the `criterion` column and keep the `low` and `high` rows separate.

1. In `refined-members.csv`, the 18 source fractions for each solution sum to one. Sum the products of `source_fraction` and `ice_kg` within each solution, including parcels that lost all their ice. You should get 7.543603 and 41.108392 kg per equivalent kg H₂.
2. In `refined-channels.csv`, compare `refined` with `target_middle` for each of the 20 channels. Across both solutions the largest absolute difference is 3 × 10⁻¹¹ at the precision printed in the CSV. The `max_bin_error` column in `refined-profiles.csv` gives the value before the channel fractions were rounded (2.97 × 10⁻¹¹ for the lower inventory). Comparing with `target_empirical` instead tests agreement with the digitized flight. In the 31–35 µm channel that column contains about 0.0000384 of the count, while the fitted target is zero.

The second command also needs NumPy, pandas and Matplotlib. `braun-results/matched-optical-populations.png` shows the physical sizes of crystals the simulated probe admitted to its broad channel, their collected scattering response, and all 20 reported channel fractions. The same command redraws the flight-and-probe schematic at `pulse/optics/overview.png` and the three-passage size bounds at `plume/flight-bounds.png`. The launcher verifies SHA-256 hashes before writing input tables to the output directory. Use a fresh directory for an independent replay.

## Which data are measured?

Braun et al. reported apparent ice count per equivalent kg H₂ and effective diameter for three timed spectra. We digitized channel boundaries and densities from the supplement and the gas, temperature and ice traces from Figure 7. The center line and visible stroke limits are graphical readings. The published figures provide neither the probe’s flight-specific pulse thresholds nor a synchronized record of individual particles. The DLR catalogue records the release schedule for the flight data. [Braun et al., article](https://doi.org/10.5194/amt-19-7951-2026) · [Supplement, Figure S1](https://doi.org/10.5194/amt-19-7951-2026-supplement) · [Flight record](https://halo-db.pa.op.dlr.de/dataset/11644)

| Archive members | Quantities and interpretation |
|---|---|
| `spectra/bins.csv`, `bounds.csv`, `witness.csv`, `subchannel.csv` | The first table gives raster coordinates, optical edges in µm, digitized heights, normalized channel fractions and the separately reported emission index and effective diameter for each spectrum. The other tables hold constrained mass bounds and constructive within-bin sizes. |
| `tracer/figure7-digitized.csv`, `figure7-native-digitized.csv`, `matched-windows.csv`, `passage-water.csv` | Seconds from 20:20 UTC, ice number per cm³, N₂O in ppbv, CO₂ and H₂O in ppmv, RH over ice in percent, temperature in K and distance in m. Two readings of the same figure test graphical precision. Passage rows compare plume and adjacent background. |
| `actual-blanks/contrasts.csv`, `conditions.csv`, `confidence/*.csv` | Flight-local sham passages, synthetic equal-mass size distributions, vapor precision and power sensitivities, and finite pulse-count designs. Synthetic tests carry their target counts and uncertainty assumptions. |
| `parcel/figure9c-reference.csv`, `parcel/physics/benchmark.csv`, `parcel/inverse/*.csv` | The published near-source liquid-water RH profile, its modeled return distances and gas-conditioned reconstructions. `source_fraction` is the weight on an equivalent kg of source. `three-scenario-sizes.csv` gives the corresponding broad-channel cumulative size distributions. |
| `pulse/optics/matched-figure-data.csv`, `scattering-figure.csv`, `crossings.csv`, `thresholds.csv` | Physical sizes of crystals assigned to the broad optical channel, the plotted section of the angular scattering curves, the physical diameters giving each threshold, and the ordered signal cuts. The response has units of µm² of collected cross section. |
| `pulse/optics/refined-inputs.csv`, `refined-members.csv`, `refined-profiles.csv`, `refined-channels.csv` | The 150 refined trajectory input vectors, the 36 member rows for the pair matching the same model channel fractions, source-normalized ice in kg/kg H₂, gas constraints and all optical channel fractions. Select `criterion == "equal native channels"` for the comparison on the study page. |
| `pulse/optics/refitted-power.csv`, `raw-histogram-profiles.csv`, `source-power.csv` | Correct, wrong and inconclusive decisions for the three fixed histories, ice bounds after simulated raw-amplitude observations, and power against the emitted-water hypothesis. These tables separate identification of a fixed history from exclusion of an ice mass within the fitted bank. |

For the [orange spectrum reconstruction](observations.md#how-the-orange-spectrum-sets-the-channel-fractions), compare `number_fraction` in `spectra/bins.csv` with `target_empirical` in `pulse/optics/refined-channels.csv`. Compare `aei_per_kg` separately with `apparent_index` in `pulse/optics/refined-profiles.csv`. Neither comparison uses the absolute integral of Figure S1 as a fit target.

For the separate concentration check, `parcel/flight-checks.csv` compares the background-subtracted Figure 7 passage means with concentrations predicted from the modeled emission index and tracer dilution using ambient and standard gas volumes. The [large-crystal calculation](parcel-histories.md#a-few-pre-existing-large-crystals-could-supply-a-tail-the-model-missed) also uses the passage mean, assuming the timed spectrum’s fractions apply over the whole passage.

The graphical data are adapted from Simon Braun et al., *Towards quantifying contrails of fuel cell powered aircraft: first in-flight measurements of a fuel cell exhaust emulator*. The paper and supplement carry CC BY 4.0, subject to the individual figure credits. The archive’s `ATTRIBUTION.txt` describes the digitization and identifies the new model results. The analysis code follows Particula’s MIT license. [Article and credit](https://amt.copernicus.org/articles/19/7951/2026/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Re-evolve the parcels and repeat the fit

The numerical study used the Particula 0.4.1 source at commit `e42d3c8666acc059f1d0f0c59b34ae6a32e80cc8`, Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2 and Warp 1.11.1. Use this checkout in the active Python environment, with pandas, Matplotlib and Pillow. The physical refinement requires an NVIDIA GPU, a compatible CUDA toolkit exposing `nvcc`, a C++ compiler and `nvidia-smi`. The published run used a GeForce RTX 5060. The build defaults to the local GPU architecture. Set `BRAUN_CUDA_ARCH` to an appropriate NVCC target such as `sm_120` to select it explicitly. [Verified Particula revision](https://github.com/uncscode/particula/tree/e42d3c8666acc059f1d0f0c59b34ae6a32e80cc8)

For a checkout, run these commands from the repository root. In a downloaded bundle, substitute `replay/replay.py` for `studies/braun-contrail-water/replay.py`. Both layouts accept an explicit `--archive PATH` and `--output DIRECTORY`.

```sh
python studies/braun-contrail-water/replay.py observations --output braun-results
python studies/braun-contrail-water/replay.py refined --output braun-results
python studies/braun-contrail-water/replay.py all --output braun-full
```

- `observations` recomputes the spectrum and passage-window budgets, vapor background contrasts and simulated design analyses from the digitized figures.
- `refined` regenerates the full angular Mie response, evolves the 150 retained input vectors at 256 dry sizes, four freezing cohorts and 16,384 time intervals, and uses their refined terminal vapor, ice, volume, temperature and tracer in the refit. The whole-passage constraints include 5.921 ppbv N₂O and a unit ice-to-tracer sampling factor. Inspect `pulse/optics/refined-profiles.csv` and the channel residuals.
- `history-checks` repeats the early-water-saturation benchmark, the across-passage maximum common count ratios, and the large-particle tail comparison.
- `all` also runs the post-formation tests, constructs the parcel banks, inverts the gas-plus-detector comparison under four threshold calibrations, and repeats the fixed-history and ice-budget power calculations. `banks`, `scattering`, `optics` and `power` select those stages individually. The full-precision angular tables and particle cohorts are generated in the output directory on demand.

## Independent replay

A clean extraction reproduced 7.543603 and 41.108392 kg ice per equivalent kg H₂. Regenerating the 16,470 base trajectories, angular response, constrained refits and final CUDA refinement gave byte-identical tables for the refined profiles and plotted physical-size populations. The simulated raw-pulse mass profiles, fixed-history classification power and emitted-water test power also matched their archived CSVs byte for byte. The graphical time series are retained at four decimal places. Recalculating the flight-window statistics from them changed N₂O by at most 0.00008 ppbv and H₂O by at most 0.00016 ppmv relative to the original pixel calculation. A second extraction of the reader-facing bundle reproduced the registered budget check and the three published study figures using its compact tables and schematic source.

The archive checksum is `bbd0cabb98a676a796a959d698676495e43a6a7f15cd067dd8402ddd956145e3`. Its `SHA256SUMS` lists the individual member hashes.
