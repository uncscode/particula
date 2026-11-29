# Reproduce the Hyytiälä ice-burst analysis

This replay starts with the digital observations from 16 February 2024. It reconstructs the ground flux of visible particles, estimates travel times from the radar refreezing layer, fits the five-minute crystal record and traces arrivals back through measured winds. Every measured quantity comes from an archive file. No published figure was digitized. The authors’ plotting notebook documents their camera fields and phase definitions. [Pfeifer et al. (2025)](https://doi.org/10.1038/s43247-025-02953-3) · [Author notebook](https://doi.org/10.5281/zenodo.17434749)

## Inputs and attribution

| Archive | What the replay uses | Integrity and access |
| --- | --- | --- |
| Pfeifer et al., Zenodo | Nine netCDFs contain the camera size spectra, vertical speeds, matched and tracked particles, and vertical radar moments. The text sounding supplies altitude and horizontal winds. | The data ZIP and notebook are pinned by SHA-256. The extractor also verifies all ten individual event files. [Event data](https://doi.org/10.5281/zenodo.17434700) · [Download URLs](author-sources.json) · [Member hashes](author-members.sha256) |
| University of Helsinki 94 GHz vertically pointing radar, ACTRIS Cloudnet | Three native RPG Level-0 spectral files starting at 14, 15 and 16 UTC supply co- and cross-polar power. The analysis reads complete acquisition records and then aggregates the low-altitude gates. | Exact raw-file URLs, lengths and provider MD5s are recorded for all three hours. [Instrument](https://hdl.handle.net/21.12132/3.191564170f8a4686) · [Spectral manifest](spectra/spectral-sources.json) |
| Finnish Meteorological Institute Kankaanpää C-band radar | The lowest 0.3° sweep in each of 31 full polar volumes, every five minutes from 14:30 through 17:00 UTC, supplies horizontal reflectivity, differential reflectivity and co-polar correlation. | SHA-256 pins each full volume. File sizes and the provider’s multipart S3 ETags are also recorded. FMI distributes these data under CC BY 4.0. [FMI archive and terms](https://en.ilmatieteenlaitos.fi/radar-data-on-aws-s3) · [Volume manifest](fmi-volumes.json) |
| FMI HALO Doppler lidar, University of Helsinki weather station and SMEAR II mast | Processed lidar winds, vertical stare, Cloudnet classification, station winds, 11 raw beam scans and checked one-minute mast observations test the horizontal wind field. | The wind manifest provides every URL and SHA-256, including the exact mast query in station time (UTC+2). A second mast hash permits the service to reorder otherwise identical columns. [Processed winds](https://hdl.handle.net/21.12132/1.0d2626e5c4474cea) · [Event station](https://hdl.handle.net/21.12132/1.326dd79dc9e44654) · [Mast data](https://research.fi/en/results/dataset/48d8628f-7d74-4358-8d86-5a958cb5f320) · [Wind manifest](wind-radar/winds/wind-sources.json) |

## Run from the repository root

Use Linux, Python 3.12, curl, the HDF5 command-line tool `h5dump`, and an NVIDIA CUDA device and driver supported by Warp. The study used Particula source version 0.4.0 at commit `babd261eae60b39efd61c3c25289a1ebb6b941f9`, Python 3.12.12 and a GeForce RTX 5060. The raw cache needs about 4.5 GiB including the extracted event files. Independent GPU fits can differ slightly in the final decimals. The driver places generated tables and arrays in a separate results directory.

```sh
python3.12 -m venv .venv-study
. .venv-study/bin/activate
python -m pip install -e . numpy==2.3.4 scipy==1.16.2 matplotlib==3.10.7 \
    warp-lang==1.11.1 rpgpy==0.17.0 netCDF4==1.7.5.1.post1 \
    h5py==3.16.0 fsspec==2026.9.0 geographiclib==2.1
source_dir=studies/hyytiala-ice-burst/source
cache=../hyytiala-event-inputs
results=../hyytiala-event-results
python "$source_dir/replay.py" --cache "$cache" --output "$results"
```

The driver checks cached files before reuse and installs each new download only after its checksum matches. To fetch on a machine with network access and compute elsewhere, use the following two commands. Copy the entire cache to the compute machine between commands. A previously verified cache can also be checked again with `fetch_inputs.py "$cache" --offline`.

```sh
python "$source_dir/fetch_inputs.py" "$cache"
python "$source_dir/replay.py" --cache "$cache" --output "$results" --offline
```

For a partial run or restart, add `--stage observations`, `--stage transport`, `--stage inverse` or `--stage wind` to the replay command. Use the same cache and output paths across stages. The default runs all four in that order. The observations and wind stages run on CPU. The transport and inverse stages require CUDA.

## From observations to published comparisons

| Calculation | Method and source | Principal files generated below the output directory |
| --- | --- | --- |
| Ground reference and release height | The recorded PSD per metre of diameter is multiplied by the native bin width and measured vertical speed to give flux in m⁻² s⁻¹. Particula’s count-conserving spectrum rebinning is checked at relative tolerance 10⁻¹². A separate retrieval locates the lower refreezing transition in the measured radar moments. [Camera extraction](extract.py) · [Spectrum and reference](study.py) · [Height retrieval](extract_radar.py) · [Unclassified small-particle inventory](small_pool.py) | `camera.npz`, `reference.csv`, `upper-reference.csv`, `radar-heights.csv` |
| Delays and reconstructed supply | A study-specific double-precision Warp kernel back-projects descending particles from observed arrivals. The reference, pilot and production runs check fixed heights, radar contours and CPU parity. The forward model allocates the inferred supply (half the observed hemisphere flux) among measured speed quantiles. Imputed speeds, phase classification, radar speed and prescribed vertical-motion alternatives test the dependence on transport assumptions. [Trajectory kernel](transport_gpu.py) · [Forward model](forward.py) · [Perturbations](challenges.py) · [Speed profiles](smooth_paths.py) · [Numerical checks](conclusions.py) | `transport.csv`, `transport-run.json`, `forward-scores.csv`, `smooth-blocks.csv`, `headline-check.csv` |
| Fitted crystal supply and timing | Reverse-mode derivatives from custom Warp operators fit effective crystal yield, arrival-time modulation and travel-time mixtures to ground flux. The pilot and production fits are followed by independent CPU least squares, a linear-program routing bound and a hemisphere-size control. The yield counts observable crystal arrivals per inferred breakup, including any effects of growth, survival or sampling. [Fit](autodiff/fit.py) · [Independent checks](autodiff/diagnostics.py) · [Timing model](autodiff/routing.py) · [Parent-size control](autodiff/parent_size.py) | `autodiff/flux.csv`, `autodiff/parameters.csv`, `autodiff/timing-flux.csv`, `autodiff/scores.csv`, `autodiff/run.json` |
| Slow echo aloft | The detector identifies a slow, depolarizing component and measures excess cross-polar power in the Doppler spectrum. Adjacent heights, threshold choices, native-time reanalysis and matching the fast precipitation return test sensitivity. Reintegrated spectral power is compared independently against the authors’ radar moments. [Spectral reduction](spectra/extract_spectra.py) · [Detector](spectra/slow_echo.py) · [Authors’ spectral interpretation, Supplement §1.2](https://media.springernature.com/full/springer-static/esm/art%3A10.1038%2Fs43247-025-02953-3/MediaObjects/43247_2025_2953_MOESM2_ESM.pdf) · [Native-time refinement](spectra/refine_echo.py) · [Column comparison](wind-radar/column/column_test.py) · [Power-unit check](wind-radar/column/check_units.py) | `spectra/slow-echo-fields.npz`, `wind-radar/column/column-phases.csv`, `wind-radar/column/column-matched-fast.csv` |
| Wind paths and the storm around the camera | The wind calculations combine the sounding with lower-level lidar and surface winds, test raw beam orientation against overlapping processed scans, and backtrack camera classes to 409 m. The regional radar comparison uses geodesic gate selection with upwind, stationary and wrong-direction controls. The resulting footprints depend on the assumed wind and vertical particle speed through the layer. [Winds](wind-radar/winds/wind_evidence.py) · [Beam check](wind-radar/winds/three_beam.py) · [Radar sector](wind-radar/fetch_sector.py) · [Aligned controls](wind-radar/wind_test.py) · [Crossing times](wind-radar/footprint.py) · [Source cells](wind-radar/source_contrast.py) | `wind-radar/cband.npz`, `wind-radar/camera-crossings.csv`, `wind-radar/upwind-crossings.csv`, `wind-radar/scores.csv` |

Particula supplies the number-spectrum calculation on CPU. The trajectory and inverse operators implement this study’s kinematic hypotheses in Warp. Particle breakup and ice growth enter through observed proxies and fitted effective yields. The scattering power measured by the radar also depends on size, habit, orientation and particle motion.

After a full replay, compile the displayed figure data with the companion script. It reads the generated output tree, selects the plotted values and writes a portable ZIP file.

```sh
python studies/hyytiala-ice-burst/compile_plot_data.py "$results" --output "$results/plot-data.zip"
```
