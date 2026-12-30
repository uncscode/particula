# Reproduce the ragweed study

The [study](index.md) compares two ways of distributing water-attracting material among ragweed fragments. Start with the [short CPU example](activation.py) to recover the net droplet gains from saved counts. To redraw the figures or run the physics, use a checkout of this Particula revision with the `data` extra installed. Run the commands from its root.

## Redraw the figures offline

The [figure tables (ZIP)](../../../../website/public/study-data/ragweed-ccn/figure-data.zip) contain the plotted values and comparison tables. The [plotting script](../../../../studies/ragweed-ccn/replot.py) reads this archive directly and writes the square SVG and lossless WebP figures to `docs/images/ragweed-ccn/`. It needs no network, fit, GPU or parcel integration.

```bash
python studies/ragweed-ccn/replot.py
```

| CSV in the figure archive | Contents |
|---|---|
| trace, optical | Hours since start, visible-line mask, counter reading and limits in particles/cm³. The optical table gives fan start hour, counter and optical means, screened optical mean and optical-to-counter ratios as fractions. |
| native | Steady native runs at two resolutions. Tags −1, 1024 and 1025 denote the control, A and B. The eq columns give equilibrium CCN per grain at 0.20%, 0.33% and 0.50%. |
| delivery | Grain equivalents/m³ and relative gains for A and B at 0.4 m/s in clean air. |
| transport | One row per background, mean speed w (m/s), channel yield y and population tag. Each history column gives the percent gain. |
| narrow | One row per background variant, motion and speed. Column names give 1,000 times the geometric standard deviation. Values are percent gains. |
| edge, edge_native | Speed, net gain and percent gain for a single fine size during a pause. The first table uses 28,800 CUDA steps. The second uses Particula with the named background grid. |
| checks, pilot | Native changes of speed and CUDA time-step checks. Labels give population or geometric standard deviation. The b columns give the control, f the prescribed-history calculation and c the coupled calculation. |

Droplet counts, their differences and the contributions from background (bg) and fragment (frag) particles use cm⁻³ of final air. Peak supersaturation and relative gains use percent.

### Check a result near the 5% threshold

To recover the [effect of changing the background](ascent.md), open `narrow.csv` and select `path = pause` and `w = 0.4`. Read column `1005` for a geometric standard deviation of 1.005. The gain rises from **4.70%** for the background inferred from cloud condensation nuclei (`variant = base`) to **5.28%** for the one inferred from the size panel (`direct`). The values are already percentages.

For a numerical check of the first case, look up `path = pause` and `label = 1.005` in `checks.csv`. The refined Particula calculation gives 4.84%. Comparing 4.70% with 4.84% keeps the background fixed, while comparing 4.70% with 5.28% keeps the CUDA solver fixed.

## Repeat the native calculation

The [source tables (ZIP)](../../../../website/public/study-data/ragweed-ccn/source-data.zip) include the measurements, the two fine-mode assignments and the exact background grids. The [inventory model](../../../../studies/ragweed-ccn/model.py) checks the counter total, volume and mean κ. The [native replay](../../../../studies/ragweed-ccn/replay.py) uses the [sparse parcel integrator](../../../../studies/walser-saharan-sulfate/integrate.py). It checks the water budget, dry masses, final height and the two steady gains.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python studies/ragweed-ccn/replay.py
```

The last steady grid should give 3.28 and 6.98 extra droplets/cm³ within 0.05/cm³. The script then simulates the early and late clean ascents and the C1 pause, including seven speeds near the transitions. Allow a few minutes on one CPU core. We used Particula 0.5.0, Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0, Matplotlib 3.10.7 and Pillow 11.3.0. The initial calculations used [this Particula revision](https://github.com/uncscode/particula/tree/1aa1934dfad3fe472174403a8a34e1f80e0adf86).

## Run the CUDA comparisons

Use the [ensemble driver](../../../../studies/ragweed-ccn/sweep.py) and [study CUDA solver](../../../../studies/ragweed-ccn/parcel.cu) on Linux with nvcc and a CUDA device supporting 1,024 threads per block. This solver implements the parcel calculation separately from Particula’s native integrator. We used CUDA 13.5 on an NVIDIA GeForce RTX 5060, device zero. Each row runs an unsupplied control, passive fragments and a parcel sharing water among all particles.

```bash
root=$PWD
mkdir -p .artifacts/ragweed-ccn
cd .artifacts/ragweed-ccn
driver="$root/studies/ragweed-ccn/sweep.py"
python "$driver" pilot
mv pilot.csv pilot-7200.csv
python "$driver" pilot --steps 28800
python "$driver" edge --steps 28800
python "$driver" delivery
python "$driver" transport
python "$driver" narrow
```

Each command writes a CSV named after its argument. The 14 pilot cases test the [time step](ascent.md). Edge repeats 48 pause cases from 0.380 to 0.435 m/s. Delivery repeats 28 clean parcel runs. Transport generates all 750 combinations including 50 steady controls that we reused from the delivery study. Narrow runs 1,680 cases. The additional 700 transport cases and the narrow sweep took about 23 minutes together on the shared device. The [ascent comparison](ascent.md) explains how to group the runs. To get the plotted gain, subtract the control count from the sum of coupled background and fragment counts, then divide by the control and multiply by 100.

## Trace the inputs

- [Stone et al. (2021), supplementary file 2](https://doi.org/10.1007/s10453-021-09702-x), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The microscopy table contains original row numbers and diameters in µm derived from projected areas. The workbook SHA-256 is `5b3d73ebef7825a7bdf5d07e0b9b07c2f79e9380bcd48d32237614b94e795`.
- [Matthews et al. (2023), Table S5](https://ndownloader.figshare.com/files/40340702), file MD5 `85e3d95ead93262e6ca6771cbd65392b`. The chamber table transcribes the seven high-humidity giant ragweed sample totals and paired per-grain estimates in printed order. The [archived paper](https://pmc-oa-opendata.s3.amazonaws.com/PMC10863449.1/PMC10863449.1.pdf) has SHA-256 `aceb34757e9fc7b1705bb03d84a51cdfdf4d2e4fcfac126da9e6ed6b1515ba44`. We supply numerical readings only. Publisher artwork remains with the source.
- From the 1,500 × 922 pixel Fig. 3, take zero-based columns 141–1478. The centre of column x is (x − 140.5) × 18/1,338 hours. In rows 36–165 select green pixels with G − R above 8, G − B above 30 and R below 190. Average the selected row indices y in each column. The concentration is (161.4 − y) × 100/35.94, bounded below by zero. The visible mask distinguishes gaps from measured zeros. The [outlet calculation](methods.md) gives the flow and reading assumptions.
- For Fig. 3d, map rows 684–731 to the nearest RGB color in the reversed Spectral palette. A normalized color position u gives 10 to the power (u − 1). Integrate over log₁₀ diameter using bin edges from 0.35 µm in steps of 0.65/126 µm. For the lower optical estimate omit colors below 12/255 or farther than 45 RGB units from the palette. Divide by the upper counter reading for the lower ratio and reverse the choices for the upper ratio.
- [Perkins et al. (2022), Fig. 3](https://acp.copernicus.org/articles/22/6197/2022/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The three tables of x and y values for each color give supersaturation (%) versus CCN (cm⁻³), dry diameter (nm) versus κ, and dry diameter (nm) versus number per log₁₀ diameter (cm⁻³). We averaged colored pixels by column, interpolated gaps and smoothed each curve over 4–5 pixels. We combined logarithmic and linear CCN panels across 0.6–1% supersaturation. The figure PNG has SHA-256 `721e9ed6337b35bad02a3fe476a3cc2184c2d292c0b955f51a7005a1d11090ce`.
- [Marinescu et al. (2019), Table 1](https://acp.copernicus.org/articles/19/11985/2019/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The autumn table gives four lognormal modes with number per cm³, median diameter converted to nm and geometric standard deviation.
- The modes table gives centres in nm and number fractions at low and high κ for A and B. The [inventory equations](methods.md) specify the constraints. The remaining grids give diameter in nm, number per cm³ in each bin and κ. Base grids drive CUDA, numbered clean grids drive steady refinement and the early, late, pause and upper grids refine the region around each background cutoff.

The SHA-256 digests of the downloadable archives are below.

```text
726e081843cb30cd84b774573b972c69dda940715de2a702f34f539f7d538e14  source-data.zip
229ea7c3530b66bcbc63785b675064a6c8ce6dddfff6f21ed8e2c253bf4738e8  figure-data.zip
```
