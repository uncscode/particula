# Reproduce the cloud scavenging comparison

The [main study](index.md) asks why the same loss of activated droplets leaves different traces in two particle size bands. You can check the size contrast and the aircraft counts on a CPU, repeat the virtual flights with the original detector, or regenerate the 32 cloud ascents on a GPU.

## Check the two contrasts without a GPU

Use Python 3.12 and install Particula with `python -m pip install 'particula[data]'`. Extract the full ZIP download from the [worked calculation](analysis.py). Leave the enclosed [figure-data.zip](../../../../website/public/study-data/camp2ex-scavenging/figure-data.zip) compressed beside `example.py`. Run the script from that directory.

```bash
python example.py
```

In `virtual/activated.csv`, the columns `small` and `large` are the activated fractions for each dry size band. Subtract `small` from `large` and multiply by 70 to get the loss gap in percentage points. For blocks 0–3 the gaps are **57.93, 29.37, 57.20 and 12.12** percentage points. The script rounds to one decimal place. The variable `z` identifies the same condition as `block` in `virtual/sensors.csv`.

For the aircraft comparison, `curves.csv` gives the dry diameter cutoff `D` in nm and the cumulative counts `flat` and `measured` per standard cm³. At 100 nm the uniform model exceeds the aircraft spectrum by 16.07. At 125 nm that excess is 27.84.

## Redraw the figures and repeat the virtual flights

Use a [Particula checkout containing the study](https://github.com/uncscode/particula/tree/main/studies/camp2ex-scavenging). To check the seeded results, use the original versions of Python (3.12.12), NumPy (2.3.4), SciPy (1.16.2), Polars (2.2.0) and Matplotlib (3.10.7). Run these commands from the repository root.

```bash
python studies/camp2ex-scavenging/figures.py
python studies/camp2ex-scavenging/detection.py
python -m scripts.render_literature_tocs camp2ex-scavenging
```

The first command redraws both results figures under `docs/images/camp2ex-scavenging/`. The last renders the editable gallery illustration. Neither runs a simulation. The middle command uses the [aircraft inputs](../../../../website/public/study-data/camp2ex-scavenging/forcing.zip) and [calibrated detector](../../../../website/public/study-data/camp2ex-scavenging/detector.zip).

The detector archive contains a fixed linear discriminant and two thresholds in `weights.json`. We fitted the discriminant to simulated flights using a contrast between size bands and 16 residuals from a nonnegative fit to the source spectra. For each test we calculated the 97th percentile of control scores in each of four calibration conditions and used the highest value as the threshold. Adding volume changes the score by five times the natural log of predicted divided by observed dry volume.

The detector archive’s `response.json` gives the projected results of the 32 ascents. Its axes are condition, source layer, removal rule and observable. Each row begins with number per standard cm³ and dry volume in µm³ per standard cm³. Three groups of 28 channel counts follow, at diameter multipliers 0.98, 1 and 1.02. The first rule removes particles uniformly across sizes. The second removes 70% of activated droplets. We match the number of survivors under the two rules separately for each layer.

For the source particles we assumed a Gaussian response in log diameter with standard deviation 0.035. Background counts were already in instrument channels. We drew Poisson counts for 14 standard cm³ with log gain scatter of 5% across the instrument and 3% per channel. The independent volume measurement has 5% log scatter.

We sampled 500 pairs per condition with seeds 197000, 197010, 197020 and 197030. Each pair shares the source mixture, exposure, diameter offset and instrument gains. The two readings have separate counting and volume noise.

The script checks the size-only and combined tests against the archived rates. In the fastest, most soluble case the combined test detects 332 of 500 preferential losses and flags five controls. The script holds the original training fixed. The later retraining study in `virtual/challenge.csv` used different thresholds and 600 pairs per condition.

## Regenerate the four activation cases

Use a separate environment for the original [Particula revision](https://github.com/uncscode/particula/tree/2a9e180717e5a525bd3d95c9e075a0b5f5df35de). Keep the working directory at the root of the checkout containing the study. This path requires CUDA device 0.

```bash
python -m pip install 'particula[gpu,data] @ git+https://github.com/uncscode/particula.git@2a9e180717e5a525bd3d95c9e075a0b5f5df35de' numpy==2.3.4 scipy==1.16.2 warp-lang==1.11.1 polars==2.2.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python studies/camp2ex-scavenging/physics/replay.py --particles crossed.csv
python studies/camp2ex-scavenging/detection.py --particles crossed.csv
```

We used an NVIDIA GeForce RTX 5060. The original 32 ascents took about 92 seconds with compiled kernels. `replay.py` writes 15,360 weighted particles to `crossed.csv`. Then `detection.py` projects their dry diameters onto the detector channels. Compare the resulting rates with the saved-response run above.

We represented each of eight layers by 160 statistical particles in each of three dry size bands. Speeds share a particle draw at fixed composition. The two compositions use separate seed families. Soluble volume fraction sets [hygroscopicity](https://doi.org/10.5194/acp-7-1961-2007) through κ = 0.10 + 0.43 times that fraction. Parcels start at 277 K and 594 hPa. We follow [condensation with latent heat](../../../theory/dynamics/condensation-equations.md#condensation-with-latent-heat) for 300 m, saving every 0.5 m with relative solver tolerance 5 × 10⁻⁷.

The original calculations supported particle-specific κ and extra resistance to heat and mass transfer. These four cases use a single κ per parcel and zero extra resistance, so the public replay calls the scalar CUDA solver directly. We verified the initial particle inventories and the reduction from archived final radii. The public solver call has yet to be compared end to end with the original CUDA runs. Earlier resolution and seed checks are in `virtual/resolution.csv`.

## Trace the input measurements and supporting tests

The figure archive includes `inputs.json` with source identifiers and SHA-256 checksums, and `methods.json` with [Particula’s](https://doi.org/10.5281/zenodo.6634653) recorded method references and coverage gaps. The scripts above replay the central comparisons. The archive also preserves results from separate sensitivity tests. Replotting does not repeat those fits or retrieve raw aircraft and radar archives.

| Evidence | Source and selection |
| --- | --- |
| Published dilution and removal | [Qian Xiao’s figure archive](https://doi.org/10.5281/zenodo.19616059), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We realigned timestamps, integrated particle sizes and recomputed fits and model averages. See `f4.csv`, `f7.csv` and `normalization.csv`. |
| Aircraft forcing | [NASA CAMP²Ex](https://doi.org/10.1175/BAMS-D-21-0285.1), P-3B RF14, 25 September 2019. Retrieve the listed granules through NASA Earthdata. Match R1 dry mobility spectra to R3 merge times minus 0.5 s. Use instrument and inlet flags of zero and valid channels 1–28. The 14 outflow seconds are 24707–24715, 24723 and 24735–24738 UTC seconds after midnight, inclusive. |
| Layer mixtures | In the forcing archive, `layers.csv` contains eight altitude intervals in km and three air weight profiles. The reference is uniform entrainment. In `spectra.csv`, each layer column gives number per standard cm³ per decade of dry diameter. The 22 rows of `background.csv` are integrated channel counts. The 14 rows in `dilution.csv` give time and mixing fraction. |
| Source uncertainty | `clusters.csv` omits one sampling stretch at a time. `attainable.csv` and `split_challenge.csv` bound alternative mixture errors. `virtual/omission.csv` and `virtual/shapes.csv` test missing samples and hypothetical additions. `transport/camp_*.csv` records the timing and gas constraints. |
| Second cloud | `processes/means.csv` and `processes/effects.csv` report droplet counts per ambient cm³ and peak supersaturation in percent where applicable. `processes/derivatives.csv` compares automatic differentiation with centered differences. These are separate 100 m simulations. |
| Storm test | [NOAA NEXRAD Level II](https://registry.opendata.aws/noaa-nexrad/) and [NASA SEAC⁴RS](https://doi.org/10.5067/ASDC/SUBORBITAL/SEAC4RS_Merge_Data_1) on 2 September 2013. The `storm/` tables give volume hashes, radar pairs, matching counts, timing checks and concentration bounds. |

To reconstruct the eight layer spectra, use UTC seconds 24480–27000 inclusive. Exclude the 66 dilution times. Require zero cloud and filter flags in the Figure 2 data, positive concentrations in both plotted bands, valid instrument and inlet flags and finite positive methane and carbon monoxide. Average the remaining spectra by altitude. Keep the 22 high-dilution records separate for the background.

For radar retrieval, use the `site` and `filename` columns of `storm/volumes.csv`. In the `unidata-nexrad-level2` bucket use `2013/09/02/<site>/<filename>`, replacing `.npz` with `_V06.gz` for Jackson, Slidell and Mobile or `_V07.gz` for Columbus (KGWX). Compare the compressed file’s SHA-256 with `sha`.

We used 28 radar volumes to estimate winds along possible paths between the two passes. We excluded a Mobile scan at 19:30:28 UTC that failed decompression. We used the time of each radar ray. We required at least three velocity gates per radar within 5 km horizontally, 1.6 km vertically and 300 s. We solved for horizontal wind at 11.9 km using crossing angles of 30°–150° and an assumed net vertical scatterer velocity of −1 m/s. Halving the 60 s integration step changed forward misses by at most 0.031 km. The original regional comparison used [ERA5 pressure levels](https://doi.org/10.24381/cds.bd0915c6). The [field analysis](field.md) explains why the spatial overlap still limits attribution.

## Verify the downloads

The SHA-256 checksums below apply to the compressed archives.

```text
702301a1b523caaa75341a83a56a0e0eb8bea58a60fc8ba8cd42865b1047ae59  detector.zip
9d5853909e95fa39dec784267342c07240ee18e90024da1beac1b000bbf8d425  figure-data.zip
3f0573931ea95e5ea8ad5c4acba82d1c2bcc58d1c71936dd33d448a6813b5a88  forcing.zip
```

[Return to the study](index.md)
