# Reproduce the Moroccan dust comparison

To check the [chamber ceiling](index.md), run the [grain-count example](bound.py) with the [source tables (ZIP)](../../../../website/public/study-data/morocco-dust/source-data.zip). To redraw both figures, use the [figure tables (ZIP)](../../../../website/public/study-data/morocco-dust/figure-data.zip). Both tasks run offline on a CPU.

## Check the saved results

For the chamber check alone, open the [grain-count example](bound.py), download its complete ZIP and extract it. Run `python example.py` beside `source-data.zip` with Polars installed. Leave that inner archive compressed. The two scripts that redraw and check the transport comparison live in the repository. To run all three steps from the repository root with the Particula `data` extra installed, use these commands.

```bash
python docs/studies/literature/morocco-dust/bound.py
python studies/morocco-dust/replot.py
python studies/morocco-dust/analysis.py
```

The example prints a maximum of 0.403 large grains/cm³ for run 16. The saved figures use Matplotlib 3.10.7 and Pillow 11.3.0. The [plotting script](../../../../studies/morocco-dust/replot.py) writes `toc.svg` and `delivery.webp` in `docs/images/morocco-dust/`. The [analysis script](../../../../studies/morocco-dust/analysis.py) refits the chamber activity and checks the chamber and transport calculations against the saved rows. It reuses the simulated exit counts. At a 6 µm immersion midpoint, expect 55 negative differences with the counter bins and nine after adding the hypothetical coarse grains.

The figure archive contains three CSV files.

- `bounds.csv` gives fractions and counts per cm³ for the bar, legend, 40% reduction and run 16 lower whisker. The shared-drop column assumes 10 drops/cm³.
- `hits.csv` gives the number of paths reaching 1 km for bins 3–16 followed by the 35 µm sensitivity bin. Rows follow the source releases in time order.
- `delivery.csv` pairs the selective and uniform predictions by release. The gap is selective minus uniform in potential ice particles per m² per second of source emission. Zero midpoint means full immersion. Extra area is a fraction of the original area. The figure sorts both series by the gap without extra area.

To trace one line in the delivery figure, start with `seed_index` 49 in `releases.csv` from the source archive. That row connects two different keys in the figure archive.

1. Match 49 in `hits.csv`. Divide each count by 2,097,152 paths. For bin 3, 98,306 paths reached 1 km (4.69%). For the added 35 µm grains, none did.
2. Take `start_s` 44100 from the same release and select both rows with that start and `midpoint_um` 6 in `delivery.csv`. Subtract `uniform` from `selective` within each row.
3. With `extra_area` 0 the gap is −55.33. At 0.10 it is +18.58 potential ice particles per m² per second of emission. These are the endpoints of one line. The [reported medians](index.md#grains-beyond-the-counter-range-can-reverse-the-comparison) summarize all 70 pairs.

## Trace the chamber measurements

The source archive contains selected, converted and aligned records under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We transcribed and digitized [Vergara-Palacio et al. (2026)](https://acp.copernicus.org/articles/26/9113/2026/) and extracted their [AIDA data, record 17933358](https://doi.org/10.5281/zenodo.17933358).

- `chamber.csv` joins Table 1 Id to `exp_id_label` in `morocco_aida_inas_dataset.nc`. Split the temperature and `ns_linear` sequences at cumulative `naida_temp_exp` counts and take the last entry for runs 5 and 16. Multiply the tabulated number and area by 100 to obtain grains/cm³ and µm²/cm³. The pixel columns preserve the [Figure 13 readings](methods.md#which-reading-controls-the-bound).
- `spectrum.csv` contains run 16 diameter centers in metres and the archived surface density per natural log diameter in m²/m³. Preserve the original order and zero entries.

## Select the source intervals

Use the [González-Flórez et al. FRAGMENT data, version 1](https://doi.org/10.5281/zenodo.7956203) with the [campaign description](https://acp.copernicus.org/articles/23/7177/2023/). The two counters also contribute to the derived diffusive flux, so the flux cannot independently validate those counts.

Read the NetCDF variables `psd_lower_15avg`, `psd_upper_15avg`, `diff_flux_nb_15avg`, `u_star_law` and each file’s `time`. Treat −9999 flags and nonfinite values as missing before filtering. Bin numbers start at one.

1. Start with the 2,625 lower-counter rows. Keep finite, nonnegative counts in bins 2–16, excluding the inefficient first bin. Number the 2,590 surviving rows from zero to obtain `seed_index`.
2. Match UTC times exactly. Counter time starts on 4 September 2019 at 00:00 UTC. Subtract 171,900 seconds from wind time, which starts on 2 September at 00:15 UTC. At release require finite nonnegative upper counts and strictly positive finite diffusive number fluxes in every bin from 3 through 16. Require positive finite friction velocity. This leaves 375 starts.
3. Keep starts with 24 consecutive positive finite quarter-hour friction velocities including the starting value. Later counter readings are unnecessary. The resulting 70 overlapping wind histories are correlated.

In the source archive, `bins.csv` gives the geometric lower edge, mean and upper edge in µm for bins 3–16. Use the geometric CSV supplied with the campaign. In `releases.csv`, `start_s` is seconds since the counter origin, `flux_3` through `flux_16` are integrated number fluxes per m² per second and `wind_0` through `wind_23` are friction velocities in m/s.

The [Panta et al. microscopy archive](https://doi.org/10.5281/zenodo.7649034) supplies the UTC intervals in `exposures.csv`. Keep the 32 free-wing impactor schedule entries with particle files. BUF_020 lacks a file. For positive overlap, each interval must start before the other ends. Treating the counter timestamp as the start, center or end of its 15 minutes gives zero source matches. Four exposures overlap longer wind histories in each case.

## Regenerate the exit counts on CUDA

The [transport script](../../../../studies/morocco-dust/transport.py) requires the `gpu` extra and a CUDA device. Run the first command for one release and its half-step check, or the second for all 70 at the original step.

```bash
python studies/morocco-dust/transport.py --refine
python studies/morocco-dust/transport.py --all
```

We reran all releases with [Particula 0.5.0](https://github.com/uncscode/particula/tree/49e00e0ee6d8fecc5d8866a5dc8a80fe08fd583c), Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0 and Warp 1.11.1. The paired replay took about 20 minutes on a shared NVIDIA GeForce RTX 5060. Each release uses eight batches of 262,144 paths, with seed `1820000 + 100 * seed_index + batch` for batches 0–7. The kernel uses single-precision random draws and double-precision transport. It checks exact counts against the archive at 1.25 s. A different random stream or device may change individual counts. See the [transport assumptions and refinement check](methods.md#what-reaches-1-km-in-six-hours).

## Verify the downloads

SHA-256 for the two study archives follows.

```text
4fb1939b1acb8dc16b60a323a92bd4c4f3f4b38a3bb8bf760353dc7b1b97d584  source-data.zip
f39405d3dde23dcc4e9bc72f39822a7c48f9e0e8356cb4025cfead217bb530be  figure-data.zip
```

Use these MD5 checksums to identify the original files from the records above and the paper’s [Table 1](https://acp.copernicus.org/articles/26/9113/2026/acp-26-9113-2026-t01.xlsx). The [Figure 13 raster](https://acp.copernicus.org/articles/26/9113/2026/acp-26-9113-2026-f13.png) has SHA-256 `2e6f873863e07f943a48b6fc934540731ea536d8273870bee249941cb1a2328b`.

```text
b333a108955eaa02481b71359a0b480c  morocco_aida_inas_dataset.nc
7695727eea0681b780a357711b4ff306  acp-26-9113-2026-t01.xlsx
83f055cc97578b45c4a6c61a7afe64b6  psd_lower_15avg_20190904_000000_integrated_bins.nc
337c94c0c60be617a261e04f939ad682  psd_upper_15avg_20190904_000000_integrated_bins.nc
6ea7b6ef1ffd78416ca89e2542885740  diff_flux_nb_15avg_20190904_000000_integrated_bins.nc
9dd3ae73e5983329809034f8f858fa99  u_star_law.nc
4c7f16c1a758683f57babe795444c41a  geometric_diameters_integrated_size_bins.csv
60eb1a19d7f54683b751c213434e1c75  particle_data.zip
```
