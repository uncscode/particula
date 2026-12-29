# Reproduce the CLOUD8 sulfur and droplet comparisons

The [CLOUD8 study](index.md) starts with four chamber expansions and asks how much dry growth the initial sulfur could supply. The second-cloud size distributions are simulations. You can check the sulfur budget and redraw every figure offline on a CPU. Repeating the parcel calculations requires CUDA.

## Check the budget and redraw the figures

From the repository root with Particula’s `data` extra installed, run the [worked example](budget.py) and the [plotting script](../../../../studies/cloud8-sulfur/replot.py).

```bash
python docs/studies/literature/cloud8-sulfur/budget.py
python studies/cloud8-sulfur/replot.py
```

The example reads the [source data (ZIP)](../../../../website/public/study-data/cloud8-sulfur/source-data.zip). With complete conversion and uniform particle loss after growth, the initial SO₂ covers 41.4% of the measured gain in run 1249.03 and 54.3% in run 1249.09. The plotter reads the [figure data (ZIP)](../../../../website/public/study-data/cloud8-sulfur/figure-data.zip) and writes three lossless WebP figures and a vector graphical abstract to `docs/images/cloud8-sulfur/`.

## How we matched the chamber runs

We transcribed Tables 4 and 5 and digitized Figure 10 from [C. R. Hoyle et al. (2016)](https://doi.org/10.5194/acp-16-1693-2016), licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Of the 31 runs, the four warm expansions below had the smallest potential salt yields from the listed SO₂. The researchers supplied gas throughout each run. For our closed-cloud calculation, we used the listed concentration as the starting supply. Keep the run identifiers as strings to preserve trailing zeros.

| CLOUD8 run | Experiment label | SO₂ assumed at the start (ppb) |
|---|---|---:|
| 1249.03 | `CLD8_20_11_1a` | 1.3 |
| 1249.09 | `CLD8_20_11_1b` | 2.3 |
| 1306.20 | `CLD8_05_12_1a` | 1.1 |
| 1306.27 | `CLD8_05_12_1b` | 0.9 |

Extract the two images on [PDF page 16](https://acp.copernicus.org/articles/16/1693/2016/acp-16-1693-2016.pdf#page=16) with `pdfimages -f 16 -l 16 -png acp-16-1693-2016.pdf panel`. The first image shows modeled growth and the second shows measured growth. We recorded the centers of the four rightmost warm asterisks in pixels from the upper left. The composition axis spans 0 to 2. In the model panel, those limits fall at x = 151.5 and 870 pixels. In the measured panel, they fall at x = 151.5 and 868.5 pixels. Use composition and the Table 4 ratios to distinguish the nearby points for runs 1306.20 and 1306.27.

Let $y$ be the pixel row measured from the top of each panel. For measured volume gain in µm³/cm³, use $10^{(290-y)/183.25}$. For modeled gain, use $10^{(284-y)/183.75}$. We interpret the plotted volume on the air-volume basis of §4.3 and Table 5. We allow four pixels, about 5%, for reading each point. Measured-to-modeled ratios agree with Table 4 within 1.7%. This agreement checks the transcription. Both ratios come from the same experiments.

For a check on the panel order, find `stage` = `1249.03` in `stages.csv`. The measured row (`yobs` = 94.5) gives 11.66 µm³/cm³ and the modeled row (`ymod` = 156) gives 4.97 µm³/cm³. In `budget.csv` inside the figure ZIP, these are `obs` and `model`. Their ratio is about 2.35, close to the tabulated `ratio` of 2.33. Dividing by `cap` instead would compare the measurement with the initial sulfur supply, a different question.

**Columns in `stages.csv`.** Each row combines one run (`stage`) with its two pixel pairs (`xobs`, `yobs`, `xmod`, `ymod`).

- `so2` and `o3` are in ppb. Initial, minimum, and dew-point temperatures (`Ti`, `Tmin`, `Tdew`) are in K. Condensable `water` is in g/m³.
- `N` is the modeled number of particles per cm³. Modeled median diameters are in nm for dry seeds (`dry`) and µm for droplets (`drop`). `act` is the modeled fraction exceeding 1 µm. `pH` is the modeled maximum.
- `ratio` is measured growth divided by modeled growth. `neutral` is the ammonium-to-sulfate molar ratio. Gas ammonia is in ppt (`nh3ppt`) and mol/cm³ of air (`gasNH3`). Initial particle ammonium (`seedNH4`) and peak additional ammonium (`peakNH4`) use the latter units.

## What records are missing?

We found no synchronized records of gas input, pressure, and particle counts for these four runs. A [CERN overview](https://indico.cern.ch/event/324468/contributions/1707937/attachments/628683/865191/kirkby_cloud_spsc_24JUN14.pdf#page=13) lacks the run key. [Hoyle et al., §4.1](https://acp.copernicus.org/articles/16/1693/2016/acp-16-1693-2016.pdf#page=11) report that CLOUD8 WELAS data were unavailable. A droplet reconstruction would need recoverable CASPOL records, timing against cloud onset, and checks for inlet effects during depressurization.

## Repeat the simulations

Run the commands below from the repository root, keeping the study scripts and archives in their original locations. For the [ammonia ionization correction](methods.md), we reran the study scripts on this page against [Particula at revision 4de74a0](https://github.com/uncscode/particula/tree/4de74a0700e5c1c9cb3a40fa27fae25ace42d354) with the `data` and `gpu` extras, Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0, Matplotlib 3.10.7, and Warp 1.11.1.

Use the [corrected sensitivity script](../../../../studies/cloud8-sulfur/sensitivity.py) here. The linked library revision still has the original −4353.09 K in its copy of the script.

The [chamber calculation](../../../../studies/cloud8-sulfur/chamber.py) runs on CPU. The [tracer and parcel script](../../../../studies/cloud8-sulfur/cloud.py) uses `cuda:0`. The sensitivity script compiles the [aqueous calculation](../../../../studies/cloud8-sulfur/aqueous.cpp) with g++ (16.2.1 in our replay) on Linux. Allow roughly 1–2 hours for the published cases on an 8 GiB GeForce RTX 5060.

```bash
python studies/cloud8-sulfur/chamber.py
python studies/cloud8-sulfur/cloud.py
python studies/cloud8-sulfur/sensitivity.py sample
python studies/cloud8-sulfur/sensitivity.py screen
python studies/cloud8-sulfur/sensitivity.py midpoint
python studies/cloud8-sulfur/sensitivity.py peak
python studies/cloud8-sulfur/sensitivity.py fine
python studies/cloud8-sulfur/sensitivity.py edges
```

The optional eight-ascent `sample` checks the first setting at the central peak water level. Run `peak` before `edges` to supply the coarse paired values. The correction changed the fits, screen and paired chemistry results. We reproduced the original budget, loss, tracer and spectra tables byte for byte. The [methods](methods.md) give sampling seeds, assumptions, and refinement results.

Compare the CSVs in `.artifacts/cloud8-sulfur/` with the figure archive. For paired differences, subtract the finite SO₂ result from the maintained SO₂ result.

| CSV members | What to compare |
|---|---|
| `budget`, `loss` | Corrected gain, available salt and residual gap in µm³/cm³, survival fractions and duration in seconds |
| `tracer`, `spectra` | Tracer uptake at two step counts and cumulative counts per cm³ at or above each wet diameter in µm, by height in m and speed in m/s. `held` in the spectra flags maintained SO₂. |
| `fits` | Multipliers, growth, pH and peak additional ammonium in µmol/m³ |
| `screen` | Counts passing the growth test (`near`) and all three tests (`joint`). Among the cases passing the growth test, `median_peak_nh4` gives the median peak additional ammonium in µmol/m³ of air. With `follow=1`, this includes ammonium supplied as sulfate forms. |
| `midpoint`, `peak`, `fine` | Median paired differences in growth (µm³/cm³) and counts (cm⁻³) at or above 3 µm, at or above 6 µm, and from 3 to under 6 µm. `delta` adjusts liquid water in g/m³. |
| `water`, `edges` | Individual 1249.09 ammonia-fit differences by setting `j` and refined endpoints with original values prefixed `old_` |

## SHA-256 checksums

- Article PDF — `715d759e1858881d350dabedf8a8fb60bd532c420dfcbb805f93fb5d240e0f7e`
- Source ZIP — `ea7b6eb8130fbb093845b873c3a1d426d6dc713981970997943dd0d932001eda`
- Figure ZIP — `6672f810d41452eaf41012c9aa20cdcbcdd11c63c3293e6f5bfa28554fcf5cc7`
