# Reproduce the evaporation study

Use the two data archives to [see the measured contrast](measurement.md), redraw the figures or repeat the calculations. Redrawing uses saved numbers and requires no network or simulation. Repeating the physics uses Particula on the CPU. Rebuilding the measurements from the original files is a separate, optional audit.

[Calculation inputs](../../../../website/public/study-data/xie-matrix/source-data.zip) · [Figure data and diagnostics](../../../../website/public/study-data/xie-matrix/figure-data.zip) · [Analysis entry point](../../../../studies/xie-matrix/study.py) · [Plot source](../../../../studies/xie-matrix/replot.py)

The input archive contains 21 tables. The results archive contains 85 tables, including selected rows from larger grids and summaries of individual flights. A full run writes 90 tables with 23,754 rows. These SHA-256 digests identify the packaged files.

```text
6f7c5bf79793bffab99d59e6b9f2ac738b9ee9ff3eb59b548dd9813146f235f0  source-data.zip
75a028cd8f35c847da1928913c27f0de220e1c9defeb8b7d16691bc5fdb45310  figure-data.zip
```

## Check the two doses without a simulation

Download [figure-data.zip](../../../../website/public/study-data/xie-matrix/figure-data.zip) and open a terminal in the directory containing it. This check uses only the Python standard library. Leave the archive compressed. At 5 µg/m³ and 900 s the table contains **three** W1c rows. Choose `literal` and `blocked` for the [headline comparison](index.md). The `diffusion` row tests a [different explanation for slow release](transport.md#a-later-sample-can-expose-slow-diffusion-throughout-the-particle).

```bash
python - <<'PYTHON'
import csv
from io import TextIOWrapper
from zipfile import ZipFile

with ZipFile("figure-data.zip") as archive:
    with archive.open("pulses.csv") as data:
        for row in csv.DictReader(TextIOWrapper(data, encoding="utf-8")):
            if (row["sample"] == "W1c" and float(row["mass"]) == 5
                    and float(row["t_s"]) == 900
                    and row["model"] in {"literal", "blocked"}):
                print(row["model"], round(float(row["escape"]), 5),
                      round(float(row["uptake"]), 5))
PYTHON
```

Expect `literal 0.48885 0.51068` and `blocked 0.48885 0.18802`. The first number is the fraction of a particle dose released. The second is the fraction of a separate vapor dose taken up. To compute what stayed in the starting phase, subtract each number from one.

## Redraw or rerun

Work at the repository root in a Python environment with `particula[data]` and Pillow. Keep the full `studies/xie-matrix` folder together. The one-file chamber example is independent of these data archives. We used Python 3.12.12, Particula 0.5.0, NumPy 2.3.4, SciPy 1.16.2, Polars 2.2.0, Matplotlib 3.10.7 and Pillow 13.0.0. The library revision was `c4e8c951090ff7c018a81cddef6ed74732e1b20a` with the local study sources added. The repository's [environment pins](../../../../website/requirements-lock.txt) record the numerical dependencies. The analysis takes about 35 seconds on one AMD Ryzen AI 9 HX 370 CPU core, excluding installation and rendering. It requires neither a GPU nor pandas.

```bash
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 POLARS_MAX_THREADS=1
python -c 'import particula; print(particula.__file__, particula.__version__)'
python studies/xie-matrix/replot.py --out replay/images
```

The plot command reads both ZIPs in `website/public/study-data/xie-matrix`. To repeat the analysis without overwriting the saved files, run

```bash
mkdir -p replay/data
cp website/public/study-data/xie-matrix/source-data.zip replay/data/
python studies/xie-matrix/study.py --source replay/data/source-data.zip \
    --out replay/data/figure-data.zip --tables replay/tables
python studies/xie-matrix/replot.py --data replay/data --out replay/recalculated
python studies/xie-matrix/oracle.py
```

The optional `--tables` directory includes complete per-pass diagnostics and sensitivity grids. Scientific assertions are part of the replay. Keep Python assertions enabled. For the short [sampling-window example](pulse.py), run `python docs/studies/literature/xie-matrix/pulse.py`.

A successful rerun prints the import path, versions, selected rows and table count. Verify that Particula came from your checkout. At 900 s the two release fractions should both be 0.48885 and the uptake fractions should be 0.51068 and 0.18802. Small floating-point differences across environments may alter regenerated checksums.

## Check the central numbers

Each archive contains UTF-8 CSV tables. A blank means an unavailable or inapplicable value. Concentrations are in µg/m³ unless labeled otherwise. Log concentrations and pressures are base ten. The gas and particle transfer fractions use the initial tracer dose.

The effective saturation concentration ($C^*$) has units of µg/m³. The workbook reports apparent $C^*$ from heated samples. In the model, $K$ denotes the equilibrium $C^*$ for a fully accessible host. Lower $K$ puts more tracer in particles at fixed dry organic mass concentration.

| Figure or result | Table and selection |
|---|---|
| Uniform start, uptake and graphical abstract | `pulses.csv`, W1c, mass 5, time 900 s. Compare `literal` with `blocked` in `escape` and `uptake`. `fits.csv` gives $a$, accommodation and bulk diffusivity. |
| Dilution with two starting masses | `trajectories.csv` and `plumes.csv`, W1c, baseline. The initial gas ratio converts particle-dose retention to total-dose fraction. |
| Enrichment before dilution | `preparation.csv`, 96 shells, no wall sink, 30 minutes. Compare `db` of zero and $2.08\times 10^{-21}$ m²/s. `b` measures the fast share of particle tracer. |
| Enriched start and changing access | `switch_curves.csv`, `conditioning.csv`, start `equal`, cases `dry` and `late`, 96 shells. Subtract `high` from `low`. `mode_check.csv` compares a second solver. |
| Temperature audit | `panel_a.csv`, `panel_b.csv`, `line_fits.csv`, `peak_temperatures.csv` and input `maxima.csv`. Sum `above_623` in input `peak_counts.csv`. |
| Chamber precision | `choices.csv`, model `native`, and `power.csv`. The power calculation uses the smaller of the two refined signals in `native.csv`. Seeds, thresholds, false calls and detections are recorded. |
| Solvent and calibration | `water.csv` and `growth.csv` use water mass per dry mass, humidity as a fraction and diffusivity in m²/s. For the figure use W1c, unit accommodation and $10^{-5}$ m²/s. In `capacity.csv` select `solvent` or `curve`. Blank `n` denotes the limit of unlimited runs. |
| Vapor removal | `split.csv`, 2 s denuder and 900 s after removal. `wall` is a vapor lifetime in minutes with zero indicating no sink. `collected` is the integrated vapor capture per starting particle dose. |
| Formula and loading selection | `gaps.csv`, `loading_curves.csv`, `loadings.csv` and `selection.csv`. `reciprocal.csv` and `odds.csv` test finite-time signals. `ramp.csv` contains synthetic peaks. |
| Oil comparison | `oil_points.csv` and `rank_bounds.csv` with exponent zero. Check `rank_witness.csv` for a limiting order at 623 K. |
| Aircraft observations and predictions | `sheridan_bins.csv`, `field_models.csv`, `timing.csv` and `pass_summary.csv`. The primary estimates use `original`. `sugar_passes.csv` includes candidate crossings without usable tracer measurements. |

The [standard-library calculation](../../../../studies/xie-matrix/oracle.py) uses a continuum Laplace inversion for the pulse, a Runge–Kutta integrator for the plume and two decay rates for vapor exposure. It prints an initial planar power calculation and checks the solvent-test power from finite-dose channel means. The dry effective-$K$ test uses `power.csv`. The solvent test uses `capacity.csv`. With the workbook argument it parses formulas afresh, infers pressures from column AB and checks the loading choice by direct search. The [diffusion mode calculation](../../../../studies/xie-matrix/modes.py) checks the two mobility histories using a different spatial representation and time integrator.

## Rebuild the measurement extracts

Create `replay/data` first if you skipped the full run. The [source file list](../../../../studies/xie-matrix/origins.csv) gives URLs and SHA-256 checksums. Obtain the [PNAS paper](https://doi.org/10.1073/pnas.2614944123), supplement and workbook from the [coauthor archive](https://aerosol.chem.uci.edu/publications/viscosity.htm). The article carries a CC BY-NC-ND 4.0 notice. The [earlier method supplement](https://doi.org/10.1021/acs.analchem.4c01003.s001) is CC BY-NC 4.0. We retain numerical readings and independent graphics. Original articles, images and workbooks are excluded.

The [flight manifest](../../../../studies/xie-matrix/granules.csv) records each filename, collection DOI, granule identifier and checksum. Use NASA Earthdata Search to retrieve the exact [FIREX-AQ R4 merge files](https://doi.org/10.5067/ASDC/FIREXAQ_Merge_Data_2) and [EESI R1 file](https://doi.org/10.5067/ASDC/FIREXAQ_Aerosol_AircraftInSitu_DC8_Data_1). The compact archive is sufficient for the full analysis. Original flight downloads may require Earthdata Login. Keep the original ICARTT filenames. Place these and the files from the source list in `originals`. The extraction step uses Poppler's `pdfimages` utility.

```bash
(
    cd originals
    pdfimages -f 3 -l 3 -png 2026_Xie_PNAS_matrix_effects.pdf fig2
    pdfimages -f 12 -l 12 -png 2026_Xie_PNAS_matrix_effects_SI.pdf figs3
    pdfimages -f 13 -l 13 -png 2026_Xie_PNAS_matrix_effects_SI.pdf figs4
    pdfimages -f 4 -l 4 -png xie24-SI.pdf ramp
)
python studies/xie-matrix/inputs.py originals replay/data/source-data.zip
python studies/xie-matrix/oracle.py originals/2026_Xie_PNAS_matrix_effects_dataset.xlsx
python studies/xie-matrix/verify_order.py originals/2026_Xie_PNAS_matrix_effects_dataset.xlsx
```

The [extractor](../../../../studies/xie-matrix/inputs.py) checks the original workbook, NIST XML and flight checksums. On each warm flight it compares the primary screen on the full merge with the compact extract. Headers supply variable units, missing codes and precision fields. The [field analysis](field.md) gives the inclusion criteria and uncertainty checks.

## Trace the manual readings

* **Xie et al., Dataset S1.** Use the second worksheet by physical row. B is the sample, E the formula, F–I the atom counts, J the molecular mass, K the signal fraction and Z, AA, AB the apparent enthalpy, log pressure and log mass concentration. For g/mol and pascals the ideal-gas conversion to µg/m³ uses $10^6$. Equation S2's $10^9$ uses kg/mol. Table S2 supplies 14 pure runs in printed order. The published 4.07 is the primary reference. The mean of the rounded rows is 4.079.
* **Xie et al., Figure 2.** Read the 2103 × 919 embedded image from the upper left with zero-based pixels. For panel A use $-5+13(x-132)/898$ for log concentration and $150(793-y)/729$ for enthalpy. For B use $250+250(x-1180.5)/897.5$ K and $12(671.5-y)/724$ for log concentration. [The digitization code](../../../../studies/xie-matrix/assay.py) records centers, bottom ink and key colors. After removing the $1/T$ concentration factor, take the median slope across pixel pairs more than 35 K apart, then the median intercept. The main fit uses a channel tolerance of 12 through 450 K.
* **Supplemental figures.** In S3, 1109 × 889 pixels, the origin for log concentration −14 is at $x=177.5$ with 35.28 pixels per decade. Enthalpy is $300(757-y)/716.5$. In S4, 2101 × 2219 pixels, read $1000/T$ from 1.8 to 3.2 between columns 1064–1842 for panel b and 146–917 for e. [Peak code](../../../../studies/xie-matrix/peak.py) saves the bands. In the earlier method's S2a use $300+(x-130)/2$ K on the 1169 × 472 image.
* **Fresh smoke.** For [Carrico et al., Figure 5](https://acp.copernicus.org/articles/10/5165/2010/), CC BY 3.0, render PDF page 7 to 1500 pixels high. In the original page orientation use the three dry Douglas fir rows at $x=667,718,729$ from the upper left. For 100 and 250 nm particles read $\kappa=(y_0-y)/391$ with $y_0=931.17$ for b and 512.83 for c. Two pixels correspond to about 0.005 in $\kappa$. The input `flame.csv` records those six manual readings. This uncertainty covers reading the plot only.
* **Independent checks.** The [ThermoML records](https://trc.nist.gov/ThermoML/10.1021/je900777q.xml) give pressure in kPa, converted to Pa. In [Pagonis et al., Figure 3B](https://par.nsf.gov/servlets/purl/10484209), use the 1422 × 725 image and $0.03(615-y)/149$ g/g, allowing about two pixels. In [Liang et al., Figure S12](https://doi.org/10.5194/acp-23-12441-2023-supplement), CC BY 4.0, render page 21 at a 1460-pixel long edge and use $1.5(450.5-y)/258.5$ for the particle fraction. The point readings are stored in the analysis sources and input archive.

[Return to the study](index.md)
