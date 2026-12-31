# Reproduce the Créteil rain comparison

To calculate the [sodium limit](budget.py), you need only the sodium and chlorine washout ratios from Table S6 of [Audoux et al. (2023)](https://doi.org/10.5194/acp-23-13485-2023). The remaining records let you check the absolute amounts, reconstruct possible drop arrival times, and test how much chlorine the falling drops could collect. The [main result](index.md) assumes that the captured particles have the pre-rain composition.

## Check the ceiling and redraw the figures on a CPU

The checkout includes [source-data.zip](../../../../website/public/study-data/creteil-rain/source-data.zip) and [figure-data.zip](../../../../website/public/study-data/creteil-rain/figure-data.zip). Keep both archives compressed. From the checkout root, use Python 3.12 or later to install the data dependencies, check the chlorine limit and redraw the figures.

```bash
python -m pip install -e '.[data]'
python docs/studies/literature/creteil-rain/budget.py
python studies/creteil-rain/replot.py
```

The example should give 15.97%, or 14.87 of 93.08 µg Cl/m² at 0.08 mm of rain. The plot command writes the gallery image and water distribution to `docs/images/creteil-rain/`.

For a standalone calculation, download and extract the full ZIP from the [budget example](budget.py) and run `python example.py` in the extracted directory with `particula[data]` installed. To redraw the figures separately, put [replot.py](https://github.com/uncscode/particula/blob/main/studies/creteil-rain/replot.py) beside `figure-data.zip` and run `python replot.py` there. The figures appear in `figures/`. Neither calculation needs a network connection after installation.

**Archive fingerprints (SHA-256)**

| Archive | Digest |
| --- | --- |
| Source | `aea157a7c4cbbab0e6b5235e658e8ea6cd6bb9f700ff4dbc16f3002aa3a25b64` |
| Figures | `5488858eb669fa30e71af247649a3b73042f107955d9ddf9a9b767022dd84fcf` |

## Repeat the particle trajectories and the rain calculations

For the full comparison, use the [study programs](https://github.com/uncscode/particula/tree/main/studies/creteil-rain) in the checkout. Start at the checkout root. These commands put the 16-layer collision efficiencies in a separate directory. `encounters.py` needs CUDA. `replay.py` uses a CPU and checks the results against the figure archive.

```bash
python -m pip install -e '.[data,gpu]'
root="$PWD"
mkdir -p .artifacts/creteil-replay
cd .artifacts/creteil-replay
python "$root/studies/creteil-rain/encounters.py"
python "$root/studies/creteil-rain/replay.py"
```

The original simulations used Particula [b0feab10](https://github.com/uncscode/particula/tree/b0feab10f20a72920d72a86ae74764f7cffd52e0). We replayed the published cases on [6dee295c](https://github.com/uncscode/particula/tree/6dee295c0593c40e8cf0ec5cdb38b245d8fafde3) with Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0, Matplotlib 3.10.7, and Warp 1.11.1. Allow several minutes on comparable hardware. The GPU was an NVIDIA GeForce RTX 5060 with 8 GiB on `cuda:0`.

The [collision calculation](methods.md) uses 41,943,040 trajectories for the selected dry salt size and flow. It retains the original random streams with seed bases 120931 and 240101. Each group of eight cases in the original sweep held four particle sizes for each of two flow fields. The selected case had zero-based index six. The code reconstructs its index in blocks of 128 without running the other cases. See [rain timing and drop counts](timing.md) for the independent seeds used to vary the water distributions and resample stations.

## The filter and bottle sampled different intervals

The R3 shower ran from 11:06 to 13:19 UTC on 11 March 2022 at 48.79° N, 2.44° E. A 1 m² funnel filled 15 bottles over 1.03 mm of rain. The authors report first-bottle depths of 0.06–0.10 mm across events. We could not recover the switch times, the local 30-second drop counts, or a chlorine recovery measurement from the paper’s data service.

The PM₁₀ polycarbonate filter sampled for 15–24 hours and stopped within a minute of opening the rain collector. The authors measured airborne elements by X-ray fluorescence. They filtered rain at 0.2 µm and measured dissolved chloride by ion chromatography and soluble sodium by atomic emission spectrometry. Figure 5 describes total elements, but the list of elements measured on rain membranes omits chlorine. We used the published values without adding a particulate chloride correction.

### The plotted concentrations reproduce both washout ratios within 1.2%

Figure 5b and Table S6 draw on the same measurements. Comparing them checks how accurately we read the plot.

The source ZIP contains our transcriptions and digitizations from the [workbook](https://acp.copernicus.org/articles/23/13485/2023/acp-23-13485-2023-t01.xlsx), [supplement](https://acp.copernicus.org/articles/23/13485/2023/acp-23-13485-2023-supplement.pdf), and figures of Audoux et al., licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The `SHA256SUMS` member identifies the source files and selected weather extracts.

- `r3.csv` gives Table S6 ratios W and pixel positions from the upper left of [Figure 5b](https://acp.copernicus.org/articles/23/13485/2023/acp-23-13485-2023-f05-web.png). At (560, 321), air is 0.0001 µg/kg and rain is 1 µg/kg. Four decades span 388 pixels right and 292 up. The [Figure 6](https://acp.copernicus.org/articles/23/13485/2023/acp-23-13485-2023-f06-web.png) chlorine panel spans 0–2 mm/h over columns 630–1005 and 10⁻⁴–10⁻⁸ s⁻¹ over rows 34–433. Sodium shares that vertical scale. Calcium has no Figure 6 entry in this extract.
- `other-storms.csv` preserves the paired R2 and R8 ratios and event windows for comparison. We used the table ratios directly for the sodium limit and inferred airborne concentrations by dividing plotted rain concentrations by W.

| R3 input | Cl | Na |
| --- | ---: | ---: |
| Ratio from plotted concentrations | 69,509 | 10,991 |
| Tabulated ratio | 69,618 | 11,119 |

If you get a ceiling of 15.81%, you have divided the ratios read from the plot (10,991 / 69,509). To reproduce the reported 15.97%, open `r3.csv` in the source ZIP and divide the `W` value for `Na` by the one for `Cl` (11,119 / 69,618). Select by element because the file also includes calcium.

Check the mass against `budget.json` in the figure ZIP. At `depth_mm` = 0.08, multiply `observed_cl_ug_m2` by the unrounded tabulated ratio. The result should match `allowed_cl_ug_m2`, about 14.87 µg/m². This step uses the assumed depth to convert a fraction into an amount per unit area.

Moving the two rain points by two pixels in opposite directions gives a chlorine-to-sodium mass ratio of 1.79–2.31 around the central 2.03. That sensitivity describes reading the plot. The paper gives no corresponding uncertainty interval on the two tabulated ratios.

### The color scale alone overestimates the storm depth

Reading the drop counts directly from the color scale gives 1.834 mm of rain, well above the observed 1.030 mm. We therefore used the measured storm depth to constrain the counts.

The file `cells.csv` preserves 132 occupied cells from Figure S1b. To recover the 1,255 × 1,027 JPEG, save the supplement as `acp-supplement.pdf` and run `pdfimages -f 2 -l 2 -j acp-supplement.pdf s1`. The 32 by 32 grid spans x = 688.5–1011.5 and y = 272–10. Indices i and j count from zero toward larger diameter D (mm) and speed V (m/s). Columns x and y locate each cell centre.

Take the median RGB in a five-pixel square about each centre. Exclude cells with all three channels above 195 and, from column 18 onward, cells where blue minus red is below 45. Match the remaining colours to the nearest median RGB along the scale at x = 1038, using seven columns and three rows per sample. The scale runs from zero at row 271.5 to 3,000 counts 262 pixels above. Fields n and err give the provisional count and Euclidean RGB distance.

| Conversion at 54 cm² beam area | Storm depth |
| --- | ---: |
| Direct count estimate using class centres | 1.834 mm |
| Subtract 21.93 counts per occupied cell, with a minimum of one | 1.030 mm |

Large drops contribute in proportion to diameter cubed. A small reading error in a dark cell can therefore change the inferred volume considerably. The calculation with five sizes per class recalibrates the offset for those sizes. It cannot recover drops absent from the plotted cells.

## Nearby records constrain conditions without resolving the first bottle

`profile.csv` contains the [NOAA IGRA v2.2 Trappes sounding](https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-por/FRM00007145-data.txt.zip) through 700 hPa. Select the two 11 March 2022 records for the archived daily extract, then the nominal 12 UTC sounding, launched at 11:15 UTC about 32 km away.

Interpolate missing heights in log pressure and subtract the [168 m station elevation](https://www.gruan.org/gruan/editor/documents/meetings/icm-15/doc/doc_530_SiteReport_TRP_2022-2023.pdf). Interpolate valid temperature, dew point depression, wind direction, and wind speed in height. Particula’s Buck vapor pressure gives relative humidity as a fraction.

`stations.csv` summarizes [Météo-France six-minute records](https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-6-minutes) under Licence Ouverte 2.0. Download the [department 94 archive](https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/MIN/MN_94_previous-2020-2024.csv.gz) and repeat with 94 replaced by 75, 77, 78, 91, 92, 93, and 95. Retain the header and 00:00–19:54 UTC on 11 March 2022. All 8,400 labels from 42 stations have QRR 9, a preliminary screening flag. RR is in mm.

East and north offsets use 111.2 km per degree with the cosine of the site latitude for longitude. The offset columns give minutes from 11:06 to cumulative depths of 0.1, 0.3, 0.5, and 0.9 mm starting at 10:00. Missing crossings stay empty. Both candidate first gauge labels, 11:06 and 11:12, are retained.

## What the figure archive contains

The gallery uses `budget.json` for first-bottle depth and elemental masses per square metre. The distribution plot reads `water.csv` in order of upper diameter edge in mm. The three quantiles give fractions of bottle water at the 5th, 50th, and 95th percentiles. Each curve retains its gauge radius and sample count.

The remaining tables let readers check the physical interpretation.

| Member | Contents |
| --- | --- |
| `flight.csv` | Ground and initial diameters in mm, flight seconds, and ratio of initial to final water |
| `capture.csv` | Two repeats for each count tilt and timing limit, Na and Cl fractions, HCl in pptv, harmonic diameter in mm, flight time in seconds, and water ratio |
| `air.csv` | Air replacement time in seconds, fractions supplied, HCl in pptv, cloud water and balance error in mm, and peak cooling in K. Zero means fresh air and −1 means isolated air. |
| `fronts.csv` | Station counts, onset intercepts in minutes, slopes in min/km, and errors in minutes |
| `bursts.csv` | Tested and accepted cases, median Na, Cl and small-drop water shares, and 5th, 50th and 95th percentiles of HCl in pptv |
| `resolution.csv` | Paired Na fractions and HCl requirements in pptv at the two resolutions, keyed by radius and Sobol index |
| `switch.csv` | Counts by radius in km and opening delay in seconds, including changes of majority among paired cases |
