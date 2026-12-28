# DCOTSS study data and reproducibility

Run the [two-population example](absorption.py) to recover the 6.18 and 1.57 m²/g EC differences in [Figure 3](index.md#a-mass-measurement-changes-the-optical-comparison). It needs Polars and the two downloads. It uses independent optical efficiencies at 550 nm for saved populations with compact cores of 40–300 nm. The full optimization and numerical checks are separate steps.

## Download the tables

- [Source measurements, figure readings and independent numerical references](../../../../website/public/study-data/sharpe-stratosphere/digitizations.zip) contain the quantities used as inputs. The MSTM and aggregate tables are simulations. The flight transcriptions and image readings are observations derived from published material.
- [Figure values and diagnostic calculations](../../../../website/public/study-data/sharpe-stratosphere/figure-data.zip) include the modeled populations, pair constraints, alternative optical responses, convergence checks and experimental design.

The source archive combines our readings with numerical extracts from other studies. See the [flight sources](#reconstruct-the-flight-inputs) and [other datasets](#inputs-from-other-studies) for attribution, transformations and reuse terms. The Sharpe article carries a [noncommercial license](https://creativecommons.org/licenses/by-nc/3.0/). Particula’s software license covers the code and does not relicense third-party material.

The source archive contains 21 tables with 10,652 rows and the figure archive contains 61 tables with 7,567 rows. All members are CSV files with headers. Blank entries indicate unavailable values or inapplicable tests. For a failed optimization, check the feasibility flag before reading the gap. Sizes and wavelengths are in nm, masses marked `fg` are in femtograms, fractions are on 0–1 unless marked as percentages and MAC is in m² per gram of the specified absorber. The aggregate libraries use BC and the compact DCOTSS model uses an EC proxy.

| Result | Members of the figure archive |
| --- | --- |
| Figure 1 and flight checks | `flight_check`, `sizes`, `summary`, `selection`, `perturbations`, `denominator`, `carrier_counts`, `diversity_check` |
| Figure 2 and projection | `offset`, `diagnostics`, `placement`, `moments`, `ratios` |
| Figure 3 and optical controls | `widths`, `populations`, `assignments`, `channels`, `coefficients`, `mstm_checks`, `multipoles`, `radial_convergence`, `quasistatic` |
| Figure 4 and aggregate checks | `aggregate`, `particles`, `fig4a`, `linkage`, `coupling`, `dual`, `positions`, `cells`, `cells_base`, `partitions` |
| Urban transfer | `transfer`, `predictions`, `hourly`, `scatter`, `scatter_bins`, `angular` |
| Figure 5 and camera tests | `quantiles`, `prospective`, `confirmation`, `camera`, `camera_check`, `challenge`, `calibration`, `paired_means`, `paired_optics` |
| Figure 6 and EC reclassification | `reference_spectra`, `flight_spectra`, `relabel`, `count_limits`, `envelope` |
| Figure 7 and area controls | `opportunities`, `reversals`, `isolated`, `shapes`, `allocation`, `crossed` |
| Whole-particle examples | `whole_counts`, `whole`, `whole_carriers` |

To check Figure 3 without running the optimizer, filter `widths.csv` to `case=nominal` and `wave_nm=550`. Read each row as a separate comparison. Subtracting `mac_b` from `mac_a` for `test=mass` gives 13.17 − 6.99 = 6.18 m²/g EC. For `mass_d43` the two populations change and the difference becomes 11.15 − 9.58 = 1.57 m²/g EC.

You can check the diameter constraint independently in `populations.csv`. Group by both `test` and `side`. Within each group, sum `core_nm` times `ec_share`. The two `mass` groups give 147.60 and 257.45 nm. Both `mass_d43` groups give 202.43 nm. Weighting by `carrier_share` instead gives a number average. To recover MAC, sum `mac_share` directly because it already includes the weight.

The displacement `u` is a three-dimensional center separation divided by host radius. For the fixed-inventory comparison use `test=images` with case prefixes `bulk`, `count`, `size`, `image` and `flight` and suffixes `_0.005`, `_0.01` and `_0.02`.

In `aggregate.csv`, select `support=range` for the 284-row window or `support=all` for 345 rows, then `model=center` for the sphere response or `model=adda` for the published aggregate. The column `cross_gap` applies the other optical response to the selected pair. In `allocation.csv` the suffix `_fixed` specifies 1% EC. The `crossed.csv` endpoints give the signed MAC difference between the reconstruction and the area prediction. The larger absolute value gives the worst gap. In `allocation.csv`, `cap` uses the spherical-cap footprint, `disk` uses squared diameter and `bars` uses the integer counts reconstructed from the size bars. In `widths.csv`, `mass_shared_cdf` matches the two predicted cumulative histograms, while `mass_radial` instead matches the second projected moment weighted by EC mass in each host bin. In `whole_carriers.csv`, an observed fraction of zero flags an unresolved stripe. In `envelope.csv`, `allowed` values of 0, 1 and 2 specify zero discrepancies, one per flight or one per audited group in each flight. The ratio column divides small by large positive fractions. The odds column uses the opposite direction, large relative to small.

## Redraw or rerun

The [full calculation](../../../../studies/sharpe-stratosphere/study.py) and [figure renderer](../../../../studies/sharpe-stratosphere/replot.py) live in `studies/sharpe-stratosphere/` in the Particula source tree. The registered example also works in its own extracted download with both ZIP files alongside it. For figure rendering alone use Python 3.12, Polars 1.36.1, NumPy 2.3.4, Matplotlib 3.10.7 and Pillow 11.3.0. The optical replay uses this checkout of Particula with its data dependencies and SciPy 1.16.2. The calculations run on one CPU without pandas. We used Particula 0.5.0 library sources at revision `c4e8c951090ff7c018a81cddef6ed74732e1b20a` plus the study files in this checkout.

For the optical calculation, start in a fresh Python environment and install from the checkout. The site illustration also uses the documentation tools in the repository.

```bash
python -m pip install ".[data]" "polars==1.36.1" "numpy==2.3.4" "scipy==1.16.2" "matplotlib==3.10.7" "pillow==11.3.0"
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 POLARS_MAX_THREADS=1
study=studies/sharpe-stratosphere
python docs/studies/literature/sharpe-stratosphere/absorption.py
python "$study/verify.py"
python "$study/check_design.py"
python "$study/check_counts.py"
python "$study/replot.py" --compare
python -m scripts.render_literature_tocs sharpe-stratosphere
```

The three checks use archived optical efficiencies, independent hypergeometric probabilities and a second formulation of the integer count problem, respectively. The last check eliminates the bar scale using pairwise inequalities. It disables the solver’s presolve step because the alternative formulation with presolve rejected a known feasible RF17 panel at 20 large positives.

Two more checks recompute optical responses. The first solves the four main [optical comparisons](optics.md#can-the-numerical-method-resolve-the-difference) directly in EC mass shares. It reads the figure heights, the flight totals and compositions and the individual position marks. Only the final comparison reads the saved gaps.

The second computes five-band mass baselines for each [label allocation](optics.md#does-the-size-allocation-change-the-modeling-decision), then checks both signed differences in `crossed.csv` with and without the mean diameter. It normalizes each population separately to the mass of a 100 nm core, matches their inverse mass scales and bounds the two residuals separately.

```bash
python "$study/check_bounds.py"
python "$study/check_allocation.py"
```

The renderer reads the archived values directly and writes seven lossless WebP figures under `docs/images/sharpe-stratosphere/`. The optional comparison decodes each image against an optimized PNG and checks identical pixels. The square illustration comes from `toc.svg.in` beside the report. Its two example radii are 0.2 and 0.5 of the host radius at the same projected offset of 0.4. Neither rendering path runs the optical model.

For a full replay, choose a new output filename. The command refuses to overwrite an existing file.

```bash
python "$study/study.py" --output dcotss-replay.zip
python "$study/verify.py" --replay dcotss-replay.zip
python "$study/replot.py" --archive dcotss-replay.zip --output dcotss-figures
```

The calculation prints the loaded Particula path and numerical versions. Allow about 20 minutes on one workstation CPU. Use `--only field`, `compact`, `aggregate`, `urban`, `experiment`, `audit` or `checks` for a partial replay. Partial archives omit some figures. The optional `--replay` check requires identical headers, values and multiplicities in every table. The order of the rows in `widths.csv` can differ because some tests were first computed separately. Different numerical builds can choose different distributions on an equally good face of the feasible set. Compare objective values, matched summaries, solver residuals and grid sensitivities before comparing individual weights.

## Reconstruct the flight inputs

The primary source is [Sharpe, Li et al., Environmental Science: Atmospheres 6, 47–60 (2026)](https://doi.org/10.1039/D5EA00127G), published online in 2025 under [CC BY-NC 3.0](https://creativecommons.org/licenses/by-nc/3.0/). We used the [open paper](https://www.osti.gov/servlets/purl/3017296) and [publisher’s supplement](https://www.rsc.org/suppdata/d5/ea/d5ea00127g/d5ea00127g1.pdf), retrieved from an [archived publisher copy](https://web.archive.org/web/20251105155401id_/https://www.rsc.org/suppdata/d5/ea/d5ea00127g/d5ea00127g1.pdf). The supplement bears the Royal Society of Chemistry copyright notice. The archives contain our transcribed quantities and derived readings. They omit the original page images, raw STXM maps and flight files.

1. Transcribe Table 1 and Tables S1, S2 and S4 into `flights.csv` and `s2.csv`. The EC column combines organic particles containing EC with and without inorganic material. Keep the published counts and percentages. Flights use their research-flight numbers. Flight 0 denotes the separately plotted combined panel.
2. Use Poppler `pdfimages -png` on PDF pages 8–10 of the paper for Figures 3, 4 and 6, page 11 for Figure 7 and supplement page 14 for Figure S7. Read native image coordinates from the upper left. `frame.csv` gives the 100 and 1,000 nm tick locations, vertical scale and composition inset limits. The diameter edges have 16 bins per decade.
3. For Figure 3, `bars.csv` records both horizontal coordinates, occupied bins, visible heights, EC stripe lengths and gray optical-counter ordinates. At the bar center take the median of 11 column heights. At the inset center take the median of three columns and locate the top of the lower EC stripe by red and blue channels exceeding green by 50 on a 0–255 scale. Use the gray trace near the midpoint of each overlap bin. Mask lettering above 10.2 cm⁻³ per decade for the three larger centers. Retain other composition spans in `classes.csv`. Figure 4A’s six OVF classes in `ovf2.csv` sum to 135 **pixels** per occupied bar.
4. Figure 6 has ten rows centered at $y=693-652(j+0.5)/10$ pixels for $j=0,\ldots,9$. Divide each colored extent by the 16.63-pixel hexagon spacing and round to whole marks. Check the color of each center against the optical-density key. `marks.csv` preserves positions, radial bins and color assignments. Optical density alone does not supply absolute soot mass.
5. In `diversity.csv`, Figure 7 has a 384-pixel interval per unit from $(155,830)$ at diversity $(1,1)$. Read colored marker centers, with vertical coordinates increasing downward, and check against a three-pixel tolerance. In Figure S7 use green coverage for the organic fraction. Only 89 separable EC-colored runs remain in the raster (`stripes.csv`). They enter both the [interval test and the whole-particle constructions](optics.md#can-whole-particles-give-different-answers) with a 0.025 fraction allowance. Adjacent runs can merge.

[Sampling, measurement ambiguities and reading sensitivity](observations.md)

### Check the figure readings against the PDFs

The [analytical chemistry supplement](https://doi.org/10.1021/acs.analchem.6c04225.s001) by Sharpe and colleagues supplies fitted reference spectra under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We extracted ordinates and derived scores. To check nine tables against the original PDFs, install Poppler and supply the three local PDF paths in this order.

```bash
python "$study/extract.py" paper.pdf supplement.pdf ac6c04225_si_001.pdf
```

The check starts from the manually located axes and marker neighborhoods. It compares the extracted rows with the archived CSVs byte for byte. This verifies the readings given the frame choices. The table transcriptions and those initial choices still require visual inspection.

- `bars.csv` and `marks.csv` use the size, composition and position readings described above, including the gray counter trace. The check matches each hexagon to a unique color in the optical-density key. In `classes.csv` we assigned each colored inset row to its closest legend color.
- For `ovf2.csv` in Figure 4A we minimized the squared RGB error across each column, requiring the six colors to occur in legend order. A class may occupy zero rows. For `diversity.csv` we used marker centers in Figure 7 and green area by flight in Figure S7. For `stripes.csv` we grouped adjacent EC-colored columns in Figure S7 and took the first with maximum EC height in each run.
- `spectra.csv` uses Figures S1–S37 on pages 9–15 of the analytical chemistry supplement. Interpolate the median green trace ordinate at each column (RGB 55, 173, 107) between frame limits at 278 and 320 eV. Use the nearest visible endpoint. If the curve meets the horizontal axis and disappears more than two pixels before the left boundary, take the zero baseline there. Compare nearest, two pixels inward and raw peak readings separately. The perturbation bounds shift the peak horizontally by one pixel in either direction for both the example and standard, varying all ordinates independently by one pixel.
- `s5.csv` uses the six legend colors in DCOTSS Figure S5B on supplement page 11. The horizontal frame runs from 801 to 1,358.5 pixels and the vertical scale is 557.5 pixels per optical density unit. The sensitivity check includes up to two pixels inward from visible endpoints and independent one-pixel horizontal and vertical perturbations of peak and ordinate readings in the two source figures.
- `masks.csv` uses color components in Figure 3B and supplementary Figure S4B. Use the difference between the strongest and weakest color channel above 80 on a 0–255 scale, eight-neighbor connectivity and hole filling. Check thresholds of 48 and 112. The scale bars give 60 pixels per 2 µm and 130 per 2.2 µm. Keep estimated spherical-equivalent diameters of at least 316 nm using a 100 nm dome height. Distances use rendered pixel centers. The columns `t1` to `t9` give fractions beyond successive tenths of the original maximum radius. The rendering grid differs from the 35 nm acquisition grid.

## Inputs from other studies

- [Beeler and Chakrabarty, ADDA archive](https://doi.org/10.5281/zenodo.7255194) and [version 1.0.1](https://github.com/beelerpayton/ADDA_datasets/tree/v1.0.1) under CC0. `adda.csv` takes all 345 data rows on the second worksheet of `ADDA_dataset.xlsx`, keeping BC mass in g, coating-to-core mass ratio, cross sections in µm², efficiencies, MAC, fractal dimension and phase shift.
- [Romshoo et al., Zenodo 7523058](https://doi.org/10.5281/zenodo.7523058) under [CC BY 3.0 Germany](https://creativecommons.org/licenses/by/3.0/de/). `mstm_cells.csv` preserves source line numbers and columns 1, 2, 3, 5, 6, 7, 16, 24, 31 and 35 from the optical database CSV. Require positive coating, $40\le c\le300$ nm, $100\le D<866$ nm and $c/D\le0.875$, doubling the reported radii. This selects 6,398 rows.
- [Wei et al., Figshare version 1](https://doi.org/10.6084/m9.figshare.31131391.v1), [workbook](https://ndownloader.figshare.com/files/61270111), [CC BY 4.0 in DataCite](https://api.datacite.org/dois/10.6084/m9.figshare.31131391.v1). Worksheet 2 supplies the six number distributions in `wei_weights.csv`. Sheets 4–6 supply measured scattering and ratios for mass ratios from 0.5 to below 8 in `wei_scatter.csv`. Sheet 7 supplies the case-coded hourly records in `wei_time.csv`. Retain missing values and compare complete records within each test.
- [Mackowski’s MSTM source](https://github.com/dmckwski/MSTM/tree/a0c982121cf9ac352531f4816639a07d814385bd) supplied independent efficiencies. We used the serial version, random orientation and two nested spheres. In wavenumber units set the outer radius to $x=\pi D/\lambda$, the inner radius to $xc/D$ and its axial displacement to $xu$. Use solution and T-matrix tolerances of $10^{-10}$. `mstm.csv` records six test cases. For `mstm_witness.csv` and `mstm_whole.csv` use the stated fixed orders of 14 below 310 nm and 20 otherwise. Forcing order 20 on small hosts produced spurious absorption in a transparent region, so those outputs were excluded. `phase.csv` stores independent 1064 nm angular checks with the intensity normalized over solid angle.
- The external smoke-size prior in [the optical sensitivity study](optics.md#which-assumptions-can-reverse-the-inference) uses approximate readings from [Beeler et al., Figure 2A](https://pmc.ncbi.nlm.nih.gov/articles/PMC11272781/). It does not enter the main comparison.

### SHA-256 checksums

```text
b3b5184d17da8a92d51959dc6771f42aee5420ba73fbf387f05af904bc84ff66  Paper PDF
15593f58e0b59b35b02f7526a26de88cb6e44d53c73245fe2aa6a665e1368fd0  Supplement PDF
6a48b314ca25345d854d30424d061c138ddbe67eadddec88bb964ef79f0f541c  ADDA_dataset.xlsx
fb2de93025da2f47db7f2ccfc0eebd3b7436d7b1bd8d143d75e1917eb3b07964  Romshoo database CSV
fbe7bd5d16b89c69fe5c980f50740871e29d6e9db25db07eaf7719cad4d9f241  Wei workbook
0dcbc077f2e2a2dc8a0298c550075bbd9a2b1bdcb3a78bae54878d14f1e6165f  Analytical chemistry supplement PDF
4b8d4e52216961735c276be6efa90f9a22e748bb05c75c5f664e61735d9efe45  digitizations.zip
7da65a8755cb13183614ee0344758b22bbb5df695fad2039df0fad862bd9babd  figure-data.zip
```

[Return to the study](index.md) · [Read the optical methods](optics.md) · [Check the reference experiment](experiment.md)
