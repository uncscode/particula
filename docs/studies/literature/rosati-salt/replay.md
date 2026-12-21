# Data and reproduction for the Rosati salt analysis

[Main findings](index.md) · [Particle model](methods.md) · [Chlorine exchange](chlorine.md)

The [chloride budget example](chloride_budget.py) checks the main result on a CPU. For the 50 nm particles in the reference calculation, the proposed reaction accounts for 0.91% of the loss required by the bicarbonate fit. The data below let you check the measured diameter, redraw the figures offline or repeat the simulations on an NVIDIA GPU.

## Three downloads

- [Digitized measurements and extraction scripts (ZIP)](../../../../website/public/study-data/rosati-salt/digitizations.zip) contains the marker positions, heat flags, calibration rules, chamber histories and source checksums.
- [Figure values and supporting calculations (ZIP)](../../../../website/public/study-data/rosati-salt/figure-data.zip) contains the plotted model series in time order, fitted endpoints, chloride budgets, sensitivity cases and refinement checks.
- [Calculation code and initial calibration (ZIP)](../../../../website/public/study-data/rosati-salt/calculations.zip) contains the Python models, reaction network search and the earlier salt and coating benchmarks. The full replay regenerates the particle grids, fits and parameter sweeps in temporary storage.

## Check the 71 nm measurement and 88 nm prediction

The 71 nm value comes from two observations. The 88 nm value comes from a model evaluated slightly later. Both refer to the 50 nm dry class at 80% instrument humidity.

1. In `mechanisms/observations.csv` from the digitizations, select `nm = 50` and `heat = 0`, then sort by increasing `t`. The last two `gf` values, 1.41706 and 1.41979, average 1.4184 at a mean time of 2.84 h after lamp onset. Multiply by 50 nm to get 70.92 nm.
2. In `chlorine/kinetic_traces.csv` from the figure archive, select `tag = proxy`, `eta = 0` and `t = 3`. The published OH reaction gives `gf50 = 1.75688`, or 87.84 nm. The `proxy` series in `chlorine/curves.csv` instead assumes every arriving OH reacts.

For the graphical abstract, open `chlorine/endpoint/parents.csv`. Choose `mode = porous`, `fill = 1`, `law = evaluated` and `factor = 1`. The fill value assumes saturation before the first visible humidity reading. Use 0.99 to test the alternate history. Each trajectory holds sodium fixed. Subtract the fraction replaced at lamp onset (`q0`) from the fitted final fraction (`goal`). The difference is also stored as `post`. Multiply `post` and the simulated loss (`delivered`) by 100 to express both per 100 sodium ions. To check the percentage of the required loss supplied by the reaction, calculate 100 × `delivered` / `post` before rounding.

| Final dry size | Required by the fit | Supplied by the reaction |
|---|---:|---:|
| 50 nm | 30.595 | 0.277 |
| 200 nm | 18.291 | 0.042 |

These numbers depend on the assumed dry packing, bicarbonate replacement and OH exposure. The researchers did not measure the chloride loss in either selected class.

## Redraw all figures offline

Use a checkout of this study. From the repository root, install the dependencies once in a Python 3.12 environment. The [plot script](../../../../studies/rosati-salt/replot.py) then reads the two data archives directly and uses the repository’s graphical abstract template and logo.

```bash
python -m pip install '.[data]' numpy==2.3.4 matplotlib==3.10.7 polars==2.2.0 pillow==11.3.0
python studies/rosati-salt/replot.py
```

The second command writes three lossless WebP figures and `toc.svg` to `docs/images/rosati-salt/`. It requires no network access, fit or GPU.

| Panel | Inputs in the figure archive |
|---|---|
| Growth at two sizes and gas predictions | `chlorine/curves.csv` and `kinetic_traces.csv`. Time is hours after UV onset. Cl₂ and HCl are in parts per trillion by volume. The shaded interval begins at 2.1 hours. |
| Activation and longer humidification | `mechanisms/ends513.csv` gives critical supersaturation (`sc`, percent). In `mixed.csv`, `f` is the fraction of chloride replaced and `twice` is the predicted diameter in nm after twice the exposure time. |
| Time course of water uptake | `mechanisms/forced193.csv` gives the predicted growth factor for each dry diameter, model and calibration window. Both time series figures use the unheated points in the digitizations. |

## Where the measurements came from

We digitized [Rosati et al. (2021)](https://doi.org/10.1038/s41598-021-89346-6), *Scientific Reports* 11, 10008, and its supplement under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The authors make the original instrument records available on request. Overlapping markers and the absence of synchronized clocks limit the comparison.

| Source | Files in the digitizations and selection rules |
|---|---|
| Figures 3a and 6 | `deep/sol/` contains activation curve pixels and 50 nm cross centers. The model uses the reported activation midpoints. `mechanisms/observations.csv` adds 200 nm plus signs. Triangles represent the separate sea salt mixture. |
| Supplementary Figure S2 | `mechanisms/chamber.csv` separates runs by color. Relative humidity is in percent. `mechanisms/controls/data.csv` records the visible controls and a second reading of Figure 6a. Zero is ozone addition for dark runs and UV onset for illuminated runs. |
| Figure 2b and supplementary Figures S2 and S3 | `chlorine/population/` records area and humidity pixels. The gas calculation uses `exp2_area_time.csv`. Its area scale in µm² cm⁻³ is inferred from the figures. |

The [methods](methods.md) give pixel resolution, time windows and exclusions. The separate first-pass points in `manual/` use image pixels from the upper left. For Figure 3a, supersaturation in percent is (x − 111.3)/919.6 and activated fraction is (528.7 − y)/477.8. For Figure 6, hours are (x − 358.5)/119.8 at 50 nm and (x − 356)/120.45 at 200 nm. Growth factor is 2 − (y − y₀)/733 with y₀ of 95 and 798 pixels, respectively. These readings cross-check the later extraction.

To inspect the source panels, retrieve the [version 1 article PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC8113565.1/PMC8113565.1.pdf), [supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC8113565.1/41598_2021_89346_MOESM1_ESM.pdf) and original JPEGs from the same directory using the filenames in `source-sha256.txt`. Use Poppler’s `pdfimages -png` on article pages 5 and 8 separately with output prefixes `ccn` and `gf`, and supplement page 3 with prefix `plate`. Check the files against the manifest. The calculation starts from the digitized tables, so this extraction is optional.

## Repeat the particle and gas calculations

Run the [scientific replay](../../../../studies/rosati-salt/replay.py) from the study checkout with all three archives in `website/public/study-data/rosati-salt/`. Use a separate Python 3.12 environment with a compatible NVIDIA driver. The reference run used Python 3.12.12, Particula 0.5.0, particula-aiomfac 0.1.5, Warp 1.11.1 and PyTorch 2.10.0+cu128. Allow about five minutes on an NVIDIA GeForce RTX 5060 with a warm kernel cache.

```bash
git clone https://github.com/uncscode/particula.git source-particula
git -C source-particula checkout af46a56b2c66f3e037c6fa5c4ba0f17c0430da4e
python -m pip install './source-particula[data,gpu]' ./source-particula/packages/particula-aiomfac \
  numpy==2.3.4 scipy==1.16.2 polars==2.2.0 warp-lang==1.11.1 \
  matplotlib==3.10.7 pillow==11.3.0
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python studies/rosati-salt/replay.py
```

The script verifies each archive against its SHA-256 digest before running the code. It takes the salt calibration in `alternatives/cost.csv` as an input, recalculates the humidity response, fits both sizes and passes the particle grids to the gas calculation. It checks the regenerated rows against the figure archive with relative tolerance 10⁻⁵ and absolute tolerance 10⁻⁷. The earlier benchmarks in `alternatives/`, including the film coverage estimate, remain fixed.

| Supporting result | Where to check it |
|---|---|
| Controls and sensitivity | `mechanisms/windows.csv` gives counts and means. `rh/sensitivity.csv` varies instrument humidity. `mechanisms/stress.csv` and `larger.csv` give the 50 nm tests and the extrema for 200 nm. |
| Exposure and conservation | `mechanisms/required193.csv` reports OH in millions of molecules cm⁻³ or vapor in µg m⁻³. `equal_na.csv` compares activation at fixed sodium. |
| Chemistry and gas exchange | In `chlorine/`, compare the balanced `pathways.csv` with the fits in `rivals.csv`, the kinetic limits in `kinetics_fine.csv` and escape times in `escape.csv`. The selected `design.csv` rows vary particle loading and area at two hours. |

We used automatic differentiation for the continuous rate fits and screened 82,948 parameter trials across seven scenarios on CUDA. The 1,080 gas cases and 486 measurement scenarios share the same observations. The coupled directional derivative agreed with central differences within 10⁻⁸. Refining the parent and time grids changed three-hour growth factors by less than 0.00046 in the main checks. An independent integration of one case agreed within 0.002 parts per trillion for both gases.

## Refinement changed the growth factors by less than 0.006

We increased the number of composition points from 129 to 513. In the chamber calculation we increased the candidate conversion grid from 65 to 193 points, the integration rate from 24 to 96 steps per hour and the composition grid along each trajectory from 9 to 17 points. The replay compares the paired calculations with `mechanisms/check.py`.

| Comparison | Largest absolute change |
|---|---:|
| Fitted endpoint supersaturation | 0.000014 percentage point |
| Growth factor with time-varying humidity | 0.0054 |
| Activation threshold with time-varying humidity | 0.00019 percentage point |

One early chemical extrapolation with 99% assumed humidity in the obscured interval ran beyond the grid of 77% chloride replacement. Only six of ten late points fell inside the grid. Its score in `error193.csv` is marked −1 and the missing predictions are omitted. Numerical refinement cannot determine whether the two instruments sampled equivalent particles.
