# Reproduce the coated-salt comparison

At 70% organic volume on ammonium sulfate, the experimental activation-derived κ rises from 0.24 for heptanesulfonate (C7) to 0.28 for octanesulfonate (C8). To trace that rise, compare the workbook entries with the predictions at the four nominal dry diameters, then use the same particle number distribution for both compounds in a rising parcel. Redrawing the five figures and graphical abstract needs only the compact plotted values. Recalculating the thermodynamics or cloud predictions uses a separate set of measurement extracts and simulation code. [Plot data](../../../../website/public/study-data/xiong-coated-salt/plot-data.zip) · [Calculation inputs](../../../../studies/xiong-coated-salt/analysis/inputs.zip) · [Analysis entry point](../../../../studies/xiong-coated-salt/analysis/replay.py)

## Redraw the figures

Run the following commands from the repository root. The plot source reads the named tables from the figure archive. The figure guide lists the provenance and columns used for each panel. [Plot source and guide](../../../../studies/xiong-coated-salt/plots/README.md)

```bash
python studies/xiong-coated-salt/plots/replot.py
```

### Check the direction of the C7 to C8 change

Only the measured means increase from C7 to C8 in this comparison.
In `activation.csv`, filter for `host = AS` and `v = 0.7` before selecting
chains 7 and 8. The `target` column holds the observed mean κ. The
`published` column holds the paper’s additive prediction. For the
phase model, match the same chain numbers in `chain_fit.csv`, which
already represents this sulfate mixture.

| Source of κ | C7 | C8 | C8 minus C7 |
| --- | ---: | ---: | ---: |
| Measured mean (`target`) | 0.24 | 0.28 | +0.04 |
| Additive prediction (`published`) | 0.34 | 0.29 | −0.05 |
| Phase model (`pred`) | 0.24366 | 0.22402 | −0.01964 |

The phase model comes close to the C7 mean but misses the direction
of the change. The differences compare means. The separate standard
deviations alone cannot determine the uncertainty of a paired difference.

## Trace the measurements

The activation workbook gives four nominal diameters and one κ mean and SD per mixture. Averaging four modeled κ values reproduces that reporting convention. Individual diameter-specific measurements and the covariance between chain means are unavailable. Organic fractions refer to dry volume. The published additive values in the Figure 2 worksheet can be used directly, including the C7 sulfate value of 0.34 at 70%. [Xiong et al. (2025)](https://doi.org/10.1029/2024JD041920) · [Version 3 workbook](https://doi.org/10.5281/zenodo.13922548)

| Quantity | Source fields and treatment |
|---|---|
| Mixture κ | Figure 2, rows 3–5 (C2), 12–14 (C7), 15–17 (C8). Columns B–F give NaCl organic volume percent, nominal sizes (nm), observed κ, SD and additive κ. Columns I–M give the corresponding ammonium sulfate values. |
| Pure-particle surface tension | Figure 3 & Figure S1, row 7 (100% organic). H–I give the C7 mean and SD in mN/m and J–K give C8. The cooperative model also uses the paper’s pure-C8 activation value of 0.15 ± 0.03. Its average over ten evenly spaced 30–120 nm dry sizes is a modeling assumption. |
| Humidity of visible separation | The 2023 Figure 6 worksheet gives paired means and standard deviations at 50%, 70% and 90% dry organic volume in columns B–G. For octanesulfonate use row 5 for ammonium sulfate and row 15 for NaCl. The worksheet interchanges the sulfonate and sulfate ester names. The published legend identifies green as octanesulfonate, and the text repeats its three sulfate-host values. Missing NaCl observations remain categorical. [Published figure and text](https://acp.copernicus.org/articles/23/8979/2023/) · [Microscopy workbook](https://doi.org/10.5281/zenodo.8079001) |
| Binary water activity | Ortona et al., Table I, p. 1105, columns 3–4 give molality (mol/kg water) and stoichiometric osmotic coefficient φ for sodium octanesulfonate at 298.15 K. The 23 transcribed pairs enter the fit through ln(a_w) = −2 × 0.01801528 × m × φ. The authors provide no pointwise SD for this series. [Primary paper](https://doi.org/10.1023/B:JOSL.0000023924.50409.B9) |
| Surface tension versus concentration | Vanhoute, p. 60, Figure 11, gives C7 open circles and C8 filled triangles in 50 mM phosphate at pH 7. The input table retains pre-CMC points used in the fits, with symbol centers in 135 dpi page coordinates. With x = 205.5 and 952.5 at 10⁻⁶ and 1 mol/L, interpolate log₁₀ concentration linearly. With y = 1068 and 581.5 at 35 and 80 mN/m, interpolate tension linearly. A two-pixel displacement corresponds to about 3.8% in concentration and 0.19 mN/m. That is a graphical sensitivity. The source gives no point-specific measurement errors. [Primary figure](https://pepite-depot.univ-lille.fr/LIBRE/Autres/2010/50376-2010-Vanhoute.pdf#page=60) |

The source checker downloads the two workbook releases, verifies their SHA-256 digests, extracts the named cells and compares all 26 retained rows. For already downloaded workbooks, pass their paths with `--activation` and `--microscopy`. The measurement and fitted-parameter tables are separate members of the input archive. [Retrieval and extraction](../../../../studies/xiong-coated-salt/analysis/acquire.py)

```bash
python studies/xiong-coated-salt/analysis/acquire.py
```

## Recalculate the physics

The original calculations used Python 3.12.12, NumPy 2.3.4, SciPy 1.16.2 and Particula revision `e580e65da612d7cfe9a45a1e1ff154e306ec11f8`. Run from the checkout containing the study with pandas and the study’s Particula and particula-aiomfac packages available. To use a separate checkout of the historical engine, replace `$PWD` in both PYTHONPATH entries with its absolute path. The native tail refit uses Warp 1.11.1 and requires CUDA. The other commands below run on CPU. The study used an AMD Ryzen AI 9 HX 370 for the CPU and an NVIDIA GeForce RTX 5060 for the CUDA objective. [Pinned scientific revision](https://github.com/uncscode/particula/tree/e580e65da612d7cfe9a45a1e1ff154e306ec11f8)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/packages/particula-aiomfac/src"
python studies/xiong-coated-salt/analysis/replay.py activation
python studies/xiong-coated-salt/analysis/replay.py parcel-pilot
```

Generated lookup tables and results go under `.artifacts/xiong-coated-salt/`. Pass `--output DIRECTORY` to each command to use another directory. The following commands use the same launcher with the task in the first column.

| Task | Calculation and output |
|---|---|
| `native` | Figure 1. Extend the methanesulfonate ion with bound methylene groups, evaluate liquid equilibrium, add the Kelvin term and find the highest resolved supersaturation maximum at each nominal size. Repeat for the original and two frozen C7 water–alkyl interaction multipliers. The three summary CSVs give the mean over sizes for each mixture. `native-refit` regenerates the six C7 response profiles and fits the interpolated objective with CUDA automatic differentiation before predicting C2. [Native phase and activation](../../../../studies/xiong-coated-salt/analysis/physics/native_tail.py) · [CUDA objective](../../../../studies/xiong-coated-salt/analysis/physics/native_tail_cuda.py) |
| `activation` | Figure 2. Use the archived C2/C7 inventories and the microscopy-calibrated interaction. The output `phase_activation.csv` gives the mean κ for each composition and the independent phase checks at the predicted barriers. `aerosol-refit` regenerates the 9th-degree response grids and fits the two organic inventory factors and common accessible salt fraction using the C2/C7 means. C8’s inventory is extrapolated as q₇¹·²/q₂⁰·². When recalibrated inputs exist in the output directory, the replay reads them. [Model and mixtures](../../../../studies/xiong-coated-salt/analysis/physics/activation.py) · [Response surfaces and fits](../../../../studies/xiong-coated-salt/analysis/physics/fit_rows.py) |
| `phase` | Figure 3. Calculate two-liquid states with independently mobile ions on electroneutral directions. Fit an interaction to a 0.0002 RT-per-dry-mole free-energy reduction at the observed 62.2% RH. Refit two profiles on the finer grid, then evaluate 59.6%, 62.2% and 64.8% RH. `phase_direction.csv` gives the plotted energy differences, and `phase_fit.csv` is the coefficient at the original activation grid. This links an equilibrium threshold to first visible separation in a drying particle. The calculation omits nucleation rates and solids. [Phase and water-activity equations](../../../../studies/xiong-coated-salt/analysis/physics/phase.py) |
| `osmometry`, `surface` | Figure 4. Refit the four-net-charge aggregate family using binary osmometry, transfer C7 by the stated CMC ratio and test the independent buffer curve. `surface` uses the frozen aggregate parameters, refits adsorption using the buffer observations and pure-particle constraints, and transfers the result to mixed particles. The Gibbs limits are in `interface.csv` and the cooperative predictions in `cooperative_mixtures.csv`. The 99.5% RH, 100 nm dry diameter and spherical area specify the chosen pure-particle scenario. [Association fit](../../../../studies/xiong-coated-salt/analysis/physics/osmometry.py) · [Cooperative surface fit](../../../../studies/xiong-coated-salt/analysis/physics/cooperative.py) |
| `parcel-pilot`, `parcel` | Figure 5. Follow condensational growth in a 100 m ascent at 0.5 m/s from a 600 cm⁻³ lognormal population. Locate activation with independent tracer trajectories crossing the Köhler maximum. Integrate 550 nm Mie extinction through the layer for drops with wet radius ≥1 µm. `parcel` generates the plotted single-population counts and height profiles, then varies the coated share at common vapor supply. Output tables are `cloud.csv`, `profiles.csv` and `abundance.csv`. [Growth equations](../../../../studies/xiong-coated-salt/analysis/parcel/growth.py) · [Tracer cutoff](../../../../studies/xiong-coated-salt/analysis/parcel/cutoff.py) · [Optics](../../../../studies/xiong-coated-salt/analysis/parcel/optics.py) · [Mixed populations](../../../../studies/xiong-coated-salt/analysis/parcel/mixing.py) |

## Replay checks

A clean copy of the analysis and its compact input archive regenerated all 18 phase-modified activation values. At 70% organic dry volume on ammonium sulfate, κ was 0.45806, 0.24366 and 0.22402 for C2, C7 and C8. The phase calculation recovered the six plotted free-energy differences. Re-fitting the four-charge osmometry family selected 16 surfactant molecules and 12 sodium ions per aggregate within this model. The surface replay recovered Gibbs tension floors of 44.98 and 42.76 mN/m and cooperative mixture κ values of 0.23798 and 0.24007 for C7 and C8.

At the four measured sulfate sizes, direct evaluation of the frozen 2.7331 tail multiplier returned a C7 mean of 0.24019 and a C2 mean of 0.41613.

The two 72-bin pilot clouds returned 290.391 droplets/cm³ for C2 and 215.545 droplets/cm³ for C7, with optical depths of 3.38724 and 3.07141. The published center points use 288 dry bins. A clean replay of the complete plotted cloud grid reproduced all nine single-population rows, 459 height-profile rows and 20 mixed-population cases at the saved precision. For ammonium sulfate particles with 70% organic dry volume, 288 bins gave 290.41, 215.64 and 232.65 droplets/cm³ for C2, C7 and C8. The full CUDA tail refit and the degree-nine aerosol response-surface refit were run during the study and have not been repeated in the clean export.
