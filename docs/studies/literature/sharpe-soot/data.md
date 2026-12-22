# Reproduce the soot imaging and optics study

To inspect the optical result, start with the [four-wavelength example](absorption.py). To redraw every figure, use the two archives below. To change a physical assumption, run the relevant analysis stage. Only the reconstruction from original sources needs the microscopy files.

## Download the measurements and calculations

- [Source tables](../../../../website/public/study-data/sharpe-soot/source-data.zip) contain 36 CSV files with measured signals, digitizations and derived inputs, including the 216-ray geometry. The 307,744-byte archive has SHA-256 `20c1fabace37bd132d29bc12a7f8daec96e8d11304bbf860557c9c4eea32cf26`.
- [Figure and sensitivity tables](../../../../website/public/study-data/sharpe-soot/figure-data.zip) contain 145 CSV files with fits, model values, control results and the inputs to the plots. The 1,789,282-byte archive has SHA-256 `e83a7190d4a3831bd864b345cc83e09875cf43f87ed9225ce640c8a94f2bb584`.

Tables are UTF-8, with column headers. The table below omits each file's `.csv` suffix. Empty fields denote unavailable or inapplicable results. In `traces` a missing blue mark is `NaN`. Integer panel numbers 1–37 follow the imaging supplement. Numbers 38–57 refer to the heating supplement. Each entry in `panels` gives the figure, material and axis calibration.

| Question | Tables to start with | Reading the values |
|---|---|---|
| Which published results can be recovered? | `fig3`, `palette`, `anchors`, `sites`, `flaming`, `site_errors`, `collage` | Seven tables digitized from the article. Marker coordinates are in page units. Map positions are reconstructed grid indices. The images do not encode mass. |
| Could a repeat establish a pattern? | `shuffle`, `condition`, `site_swaps`, `guard`, `agreement`, `registered` | Conditional randomization, trial proportions, and fixed-margin overlap counts. In `registered` the second image is the first one shifted. |
| Which score scale and cutoff? | `paper_scores`, `divisors`, `recalibrate`, `tied`, `leverage`, `site_noise` | Zero offset and loss give nominal channel readings. In `leverage`, −12 substitutes the published marker and zero keeps every reconstructed fit. `peak` in `site_noise` uses the noiseless denominator and `measured` uses the largest noisy reading. |
| Can a core evade a map? | `projection`, `pairs`, `crossover`, `detection`, `selection_summary`, `phase_power`, `majority` | Model inputs include jump ratio, beam width in nm, volume fraction and optical constants. Detection uses a separate mask and index. |
| Does three-dimensional placement matter? | `relief_summary`, `offset_summary`, `cluster`, `cluster_result`, `sphere_compare` | In `relief_summary` select 450 nm, refinement 2 and order 14. Divide the split mean by the middle mean and subtract one for each loading (`standard` and `light`). Cross sections are in µm². |
| Which material choices reverse the majority? | `prior_indices`, `fitted_indices` | In `prior_indices` select `first` = 450 and `last` = 870. Require `max_share` below 0.5 and both errors at most 0.05. In `fitted_indices` round `dc` to 92.83 nm, select limit 0.5 and tolerance 0.05, then compare `intact` with `rooted`. |
| Can optics identify a material? | `dielectric`, `third`, `witnesses`, `seed_abs`, `seed_albedo`, `shape_bound`, `charge` | Oscillator centers and widths in eV and strengths in eV². The flame point and box coordinates are digitizations. |
| Which new measurement helps? | `host_test`, `triple`, `triple_lines`, `shared`, `paired_optics`, `paired_lines`, `enhancement` | `shift` selects a fixed metrology case. `shared` reports rival divided by reference after number scaling. Match oscillator records on job number or the stated combination of shift, material allowance and share limit. For the paired search require `valid` and `score` at most one. The validity flag checks physical constraints alone. `factor` is the larger of a ratio and its reciprocal, minus one. |
| What did the reference fits show? | `panels`, `traces`, `scores`, `shifts`, `omissions` | Column and height in image pixels, energy in eV. A drop of 0 denotes the full model. |
| What did the microscope measure? | `bands`, `rays`, `gates`, `oxygen`, `thickness`, `offsets` | Optical depth and edge jumps are dimensionless. Field 93 is scan 093. The `rays` table uses coordinates relative to the particle bounding box. In `thickness` the bin width is in carbon optical depth and the offset is in fractions of a bin. |
| Which explanations fit? | `fits`, `weights`, `negative`, `stress`, `stress_curves`, `stress_blank` | Mixture weights refer to the carbon jump. Peak ratios refer to integrated fitted areas. |
| What is conserved? | `inventory`, `cross_sections`, `budget`, `densities`, `depth` | Atomic cross sections in m², mass in fg, volume in nm³, column length in nm. The assigned jump share is `x` and soot volume fraction is `f`. |
| How does the particle absorb light? | `contrast`, `benchmark`, `allocation`, `dda`, `sphere`, `section` | Optical wavelength and diameter in nm, cross sections in µm² and population coefficients in Mm⁻¹. Filter `dda` on carbon shape, 14 directions, middle layout and refinement 4 for the main figure. |
| Can another material match it? | `wildfire`, `extra_bands`, `population`, `frontier`, `index_scan`, `path_scan`, `single`, `hold_spectrum`, `hold_scan` | Weights in the corresponding example tables are number fractions. Job numbers are local to each calculation. C5_19_b in `dda` uses a path multiplier of 0.775. |
| Can a second instrument distinguish the cases? | `albedo_summary`, `diameters`, `size_ranges`, `rings` | `narrow` and `wide` count matches at ±0.02 and ±0.03 albedo. The 90° and 135° ring cross sections (`s90`, `s135`) are in µm² and the polarizations (`p90`, `p135`) are signed fractions. |
| Is the thickness effect credible? | `path_marks`, `path_series`, `path_predictions` | S7 connected marks can merge nearby points. S8 uses seven path lengths in nm and separate left and right axes. |
| Does heating affect the result? | `temperature`, `mscs`, `sp2_fraction`, `interference`, `joint`, `ideal_soot` | Temperature in °C. The scattering and mass-equivalent diameter ratio is dimensionless. Repeated temperatures can share an incandescence reading. |

## Check the numbers and redraw the article offline

Use the repository root with Python 3.12 or later and the Particula data dependencies. The [numerical checks](../../../../studies/sharpe-soot/verify.py) reconstruct the key comparisons from the tables. The [renderer](../../../../studies/sharpe-soot/figures.py) reads the ZIPs in `website/public/study-data/sharpe-soot/` directly. Leave them compressed. With dependencies installed these commands need no network, fitting, optical solver or GPU.

```bash
export PYTHONPATH="$PWD" MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLARS_MAX_THREADS=1 RAYON_NUM_THREADS=1
python studies/sharpe-soot/verify.py
python studies/sharpe-soot/figures.py --out redraw
```

Expect 181 verified tables, 17 plots and the gallery square. The renderer checks that lossless compression preserves every pixel. The study used Particula 0.5.0, Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0, Matplotlib 3.10.7 and Pillow 11.3.0. Fonts and encoders can change output bytes.

## Repeat the numerical analysis

Use new output directories. The [paper analysis](../../../../studies/sharpe-soot/paper.py) and [archive analysis](../../../../studies/sharpe-soot/study.py) both verify the Particula import path. These CPU calculations require no downloads. The paper driver covers the reference spectra, maps, synthetic optics, measurement designs and challenges. It checks the supplied third oscillator solution by forward calculation and reads saved dipole results. The archive driver covers the wildfire archive and spectral refits. Omit `--profiles` to skip the nonlinear refits. The translated blank columns in `thickness.csv` require the original field images.

```bash
python studies/sharpe-soot/check_ratio.py
python studies/sharpe-soot/paper.py --out fulltext
python studies/sharpe-soot/study.py analyze --profiles --out analysis
```

The [coating check](../../../../studies/sharpe-soot/check_ratio.py) reads the archived solutions directly, verifies the gains and prints the two-size comparison. Allow several minutes each for the paper and wildfire drivers. The two folders contain some of the same source tables. The article's seven coordinate tables are already included. To recreate them separately with a local copy of the published PDF, run the [extractor](../../../../studies/sharpe-soot/article.py) with Poppler's `pdfimages` and `pdftocairo` available. Its page and raster indices refer to the ten-page journal version. Compare outputs with their namesakes in `fulltext`. To rerun with changed inputs, replace the affected files in that folder and add `--prepared` to the first command.

```bash
python studies/sharpe-soot/article.py /local/article.pdf --out local-article
```

### Start from the public archives

The next command retrieves the public sources, reconstructs the image measurements and runs the translated blank tests. The merge step keeps all freshly measured files and supplies the additional article and model tables from the completed paper run. The commands assume GNU coreutils.

```bash
python studies/sharpe-soot/study.py raw --out rebuilt \
  --sources sources --cache archive --fetch
cp --update=none fulltext/*.csv rebuilt/
```

The raw stage also needs h5py and Poppler's `pdfimages`. We used h5py 3.16.0 and Poppler 26.11.0. Remove `--fetch` for offline use with cached originals. The [source manifest](../../../../studies/sharpe-soot/sources.json) lists 16 URLs or ZIP members, expected lengths and SHA-256 hashes. The [archive reader](../../../../studies/sharpe-soot/archive.py) checks three byte ranges totaling about 99 MB and extracts 823 members. If the server cannot deliver ranges, place the complete Zenodo `data.zip` in `archive/`. Only the required ranges are verified.

To rerun the three-dimensional calculation, use [ADDA 1.4.0](https://github.com/adda-team/adda/releases/tag/v1.4.0). We built the sequential executable in its `src` directory with FFTW3, GCC and `CFLAGS=-fcommon make -j1 seq OPTIONS="NO_FORTRAN NO_CPP NO_GITHASH"`. Substitute the path to your executable. The first command below replaces the saved synthetic dipole inputs and repeats the paper analysis. It took about 50 minutes for the projection and sphere runs on one core, plus time for the aggregate and measurement tests. The next two commands replace the wildfire dipole results and the detector rings. The last command assembles the two archives. To reuse the synthetic dipole results, skip the first command.

```bash
python studies/sharpe-soot/paper.py --prepared --out rebuilt --adda /path/to/adda
python studies/sharpe-soot/study.py dipoles --out rebuilt --adda /path/to/adda
python studies/sharpe-soot/rings.py --data rebuilt --out rebuilt --adda /path/to/adda
python studies/sharpe-soot/bundle.py --data rebuilt --dest repacked
```

Allow several minutes for the spectral analysis and about 37 minutes on one CPU core for the main dipole calculation. The detector rings took another seven minutes. Expect 298 rows of orientation averages in `dda.csv`, including refinement and angle checks. Small changes to solver output can change the ZIP checksum. Repeated runs here gave identical absorption and scattering averages but differed in the last digits of the soot contribution. Check the carbon budget, the 32 rounded coating results and the [mesh sensitivity](optics.md) before interpreting changes near a threshold.

## Follow the measurements back to the source

- [Sharpe et al., Analytical Chemistry 98, 29820–29829 (2026)](https://doi.org/10.1021/acs.analchem.6c04225) and [Supporting Information](https://doi.org/10.1021/acs.analchem.6c04225.s001). We checked the equation on page 29824, traced Figures 1–5 and compared Figures S1–S37 and Tables S1–S3. The public and journal supplements matched in scientific text and 74 extracted rasters. We found no original per-energy count arrays for Figures 4–5. Recovered colors and marker positions have limited precision.
- [Hopkins et al. (2007)](https://doi.org/10.1016/j.jaerosci.2007.03.009) provide an earlier comparison of combustion materials. [Schnaiter et al. (2003)](https://doi.org/10.1016/S0021-8502(03)00361-6) provide optical context for the spark-discharge material. [Schnaiter et al. (2005)](https://doi.org/10.1029/2005JD006046) provide the coating experiment, assumed optical indices and maximum enhancements. [Forestieri et al. (2018)](https://doi.org/10.5194/acp-18-12141-2018) provide separate measurements of bare flame aerosol. We digitized their Figures 2, 4, 5 and 6.
- [Cheng et al. (2024)](https://doi.org/10.1038/s41467-024-54506-5) and [Zenodo record 13798865](https://doi.org/10.5281/zenodo.13798865). We traced Figure 2, transcribed Supplementary Table S1 and analyzed X-ray images, processed maps, spectra and mobility data. Carbon scans 180826021, 024 and 028 formed the initial set. Scans 190309093, 111 and 113 tested transfer. The [image analysis](imaging.md) identifies each oxygen pair.
- [Chakrabarty et al. (2023)](https://doi.org/10.1038/s41561-023-01237-9) and [Shetty, Mendeley Data v2](https://doi.org/10.17632/97n9gxp5hz.2). We interpolated the first worksheet of `RI data.xlsx` linearly in wavelength, using columns C–R and the wavelength in B. Later columns repeat spectra to within 0.0005. The archive retains each interpolation bracket.
- [Mathai et al. (2023), supplement](https://doi.org/10.1021/acs.est.3c03498.s001). We traced Figures S7 and S8 on page S10, retaining marker centers and both ordinate calibrations in the [extraction code](../../../../studies/sharpe-soot/loss.py).
- [Sharpe et al., heating supplement](https://doi.org/10.6084/m9.figshare.35050379.v1) and [Corbin et al., Zenodo record 22970386](https://doi.org/10.5281/zenodo.22970386). We digitized 20 spectra in Figures S6–S11 and separately analyzed optical, density and incandescence data from Figures 1, 6, S3 and S11.
- [Henke, Gullikson and Davis, CXRO](https://henke.lbl.gov/optical_constants/asf.html). We interpolated atomic scattering factors for the carbon and oxygen jumps. The compact tables retain derived cross sections.

We transcribed numerical values and site labels from the journal figures. The article PDF and original artwork remain with the publisher. The plots here use our own groupings and calculations. The ACS supplements by Sharpe and Mathai carry [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Those terms apply to adaptations of that material. The cited Zenodo records, Mendeley workbook and heating supplement carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study tables record our transformations. The source papers, full images and original workbooks remain with their providers. The Particula software license does not replace the source terms.

[Return to the study](index.md) · [Spectral reconstruction](spectra.md) · [Imaging](imaging.md) · [Optics](optics.md) · [Heating controls](controls.md)
