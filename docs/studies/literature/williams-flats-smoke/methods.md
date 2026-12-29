# How the Williams Flats measurements constrain the parcel and heater fits

The main comparison asks how much vapor the particles took up while the plume aged. Both heaters sampled material that had already passed through that atmospheric history. Their measured fractions therefore depend on the inlet size distribution and composition as well as evaporation inside the instruments. The tests below show where the measurements constrain those quantities and which assumptions carry into the inferred vapor budget. [Study findings](index.md) · [Worked comparison](compare.py)

## Which measurements can be compared on the same clock?

The DC-8 made 21 fresh transects and intercepted the aged plume once. We divided the aged encounter into ten-minute blocks. Eight blocks had more than 50 ppbv of CO above background. For concentration enhancements we subtracted adjacent background and divided by excess CO, keeping the standard-volume convention of the aircraft record. Optical number and volume in each band use the same seconds and background to preserve additivity. A single plume encounter can contribute many blocks or instrument samples. [NASA aerosol data and instrument documentation](https://doi.org/10.5067/ASDC/FIREXAQ_Aerosol_AircraftInSitu_DC8_Data_1)

| Observation | Comparison with the model | Sampling limit |
| --- | --- | --- |
| Hot volume remaining | Compare heated and unheated optical volume for the same diameter channels. Use pooled seconds at matched ambient organic loading for the paper reconstruction and a ratio of background-corrected volume enhancements within each window for fitting. | Volume scales with the cube of optical diameter. Material shrinking past the lower detection limit disappears from the measured residue. |
| Warm organic mass remaining | Compare modeled nonrefractory organic mass fractions with the measured marks in Saide et al.’s Figure S9. Use aged and fresh inlet conditions consistent with each plotted age. | We could distinguish 39 measured marks and find nearby flight conditions for 38. The figure gives neither sampling times nor individual inlet loadings. The estimated digitization half-width is 0.006 in mass fraction. |
| Organic H:C and O:C | Compare to bulk elemental ratios from the aerosol mass spectrometer (AMS). Check background sensitivity by subtracting carbon, hydrogen and oxygen inventories before taking ratios. | Eleven fresh windows had matched elemental backgrounds. Their median H:C was 1.7421 before subtraction and 1.7420 afterward. No aged window met the same coverage rule. |

*The two heaters measure different denominators. The hot optical record includes refractory material. Figure S9 measures how much organic mass the AMS detected downstream of the warm heater. The replay script `aging-chemistry/hydrogen_background.py` calculates the adjacent-background elemental check.* [Saide et al., main paper and supplement](https://doi.org/10.1029/2022GL099175)

## How well do the mass, optical and mobility sizes agree?

Fresh particle volume inferred from AMS mass exceeded the simultaneous laser aerosol spectrometer (LAS) volume even though the two instruments placed the volume-weighted geometric mean at 283 nm. A scanning mobility particle sizer (SMPS) provides a second comparison across their common size range. For the table we retained scans with at least 80% LAS time coverage. This instrument comparison includes weak-CO windows that were subsequently excluded from the plume fits.

| Median paired volume ratio (interquartile range) | Fresh | Aged |
| --- | ---: | ---: |
| AMS nonrefractory volume / LAS volume, high AMS transmission range | 1.76 (1.31–2.01), 58 samples | 0.91 (0.58–1.24), 59 samples |
| SMPS volume / LAS volume, 100–240 nm | 1.13 (0.92–1.33), 67 scans | 1.68 (1.26–2.30), 77 scans |
| SMPS volume below 100 nm / LAS volume at 100–1,000 nm | 0.18% (0.10–0.29%) | 0.29% (0.15–1.09%) |

*The AMS comparison begins at 100 nm geometric diameter and ends at 550 nm vacuum aerodynamic diameter. Conversion to spherical geometric diameter and volume uses composition-derived density. LAS uses sulfate-equivalent optical diameter and SMPS measures electrical mobility diameter. The last row integrates 11–100 nm mobility sizes.*

The choice of size range matters even when the sample count stays the same. To recover the fresh AMS result, open `aging-chemistry/observations/size-closure-summary.csv` in the [replay archive](#reproduce-a-flight-median-or-redraw-a-figure). Select day 7, source `AMS`, minimum coverage 0.8 and no upper limit on LAS variability (`max_las_cv` set to `inf`). Read `median_ratio` for the typical paired sample.

| Size range (`scope`) | Paired samples | Median AMS/LAS volume ratio | Median volume-weighted geometric mean diameter, AMS / LAS |
| --- | ---: | ---: | ---: |
| `within_AMS_high_transmission` | 58 | 1.76 | 283 / 283 nm |
| `100-1000` | 58 | 2.34 | 361 / 292 nm |

Extending the comparison to 1,000 nm changes both the volume ratio and the agreement in diameter. The two 283 nm medians therefore describe the restricted range. Even there, agreement in where the volume is concentrated leaves the total volume uncertain.

The small unheated volume below the optical cutoff accounts for little of the fresh mass discrepancy. The aircraft had no corresponding mobility spectrum downstream of the hot heater, so this comparison leaves the volume lost below its cutoff unresolved. Even among the 48 fresh AMS samples with a LAS volume coefficient of variation below 0.30, the median AMS/LAS ratio was 1.71. Size measurements usefully constrain where the modeled mass goes. A calibration that forces perfect agreement in absolute mass and optical volume could compensate for differences between instruments by changing modeled vapor uptake.

## How do the same particles supply two heaters?

The parcel begins at the youngest measured crossing, 0.67 h after emission. Each later endpoint gets a realization initialized from that crossing. An exponential dilution history connects the source and endpoint CO enhancements. A size cohort carries particle number and mean mass of each species per particle. Brownian collisions transfer components to receiving cohorts. Each cohort’s changing volume sets its radius for evaporation and its contribution to the instrument response.

| Stage | Model assumption | What it controls |
| --- | --- | --- |
| Source | Six organic bins with saturation concentrations of 0.01, 1, 10, 100, 1,000 and 10,000 µg m⁻³ at 298 K. Optical sizes and particle counters constrain initial sizes and counts. | The fit adjusts the slope of the source volatility distribution and the amount of low-volatility organic material versus size. |
| Atmosphere | Cohorts compete for one finite vapor reservoir per organic species. Diffusive exchange includes accommodation, transition-regime transport, ideal organic mixing and curvature. Gas oxidation and particle reactions can change the available mixture. | A released molecule can recondense in another cohort. The model accumulates uptake and release separately over transfers. The oxidant reservoir can supply oxygen while organic carbon is conserved after accounting for dilution. |
| Hot optical inlet | The nominal 1.5 s exposure spends 15%, 20%, 20% and 45% of the time at 345, 425, 525 and 623 K. The same exchange equations operate throughout. | The assumed ramp and residence time set how much evaporation can occur before optical sizing. The flights give inlet dilution and manifold conditions but lack a temperature profile along the hot tube. |
| Warm AMS inlet | The model follows the inlet through 0.45 s at 300 K and 70 s at 313 K. | The outlet organic mass reflects slower evaporation at lower temperature. The single exposure approximates the published residence-time distribution. |

*The H:C-fitted cases add C₈H₁₆O₄ as a source surrogate. One also permits particle-phase conversion to C₈H₁₄O₆ at a fitted rate modulated by daylight. The flights constrain bulk elemental composition. The surrogate identity, product volatility and oxidant history are model assumptions.* [May et al., biomass-burning volatility distribution](https://doi.org/10.1002/jgrd.50828)

## What does the spread across fits include?

Bounded least squares gives each flight and measurement group a mean squared residual on a specified working scale. Optical number and volume share a measurement, so each receives half weight within the size comparison. The dry spectrum that initializes the model is omitted from its dry calibration score. The 64 H:C-withheld and 32 H:C-fitted ensemble members resample whole windows within each flight. The fresh-only and joint calibrations use matching perturbations. The reported 10th–90th percentiles summarize simulated flight medians for this fire.

| Uncertainty or numerical check | Variation | Interpretation |
| --- | --- | --- |
| Calibration and exposure | Shared triangular factors for AMS mass (0.62–1.38), fresh optical diameter (0.92–1.08) and initial count (0.80–1.20). Vary age by up to its reported uncertainty and hot residence between 1 and 2 s. | Resampling preserves shared windows across instruments. The unclocked warm-heater points are resampled separately within age group. |
| Numerical resolution | For the H:C fit with particle oxidation, refining 16 to 21 source cohorts, 24 to 48 atmospheric intervals and 128 to 256 heater steps moved nominal aged hot retention from 0.196 to 0.195 and warm retention from 0.855 to 0.857. | Aged cumulative uptake rounded to 0.017 µg per standard m³ per ppbv excess CO on both grids. The main size figure separately replays 50 and 98 source cohorts against all 48 measured optical channels. |
| Chemistry and transfer | Vary source or product volatility in separate fits and compare the fresh-only calibration with the fit to both flights. | Molecular assumptions and systematic elemental calibration sit outside the within-chemistry intervals. The eight aged blocks sample a single overnight encounter. |
| Independent water uptake | For each BAT class and molar-mass scenario, reuse the fitted dry population and vary prescribed CCN supersaturation from 0.30% to 0.38%, centered on 0.34%. | Equilibrium water masses from binary mixtures add at common water activity. The activation calculation fixes surface tension at the pure-water value and treats the core as insoluble. |

*Calibration addresses agreement with the fitted measurements. Dry extinction and cloud condensation nuclei (CCN) were withheld from every fit. The fresh-only exercise uses measured aged meteorology, age and CO at the endpoint.*

## Reproduce a flight median or redraw a figure

The replay archive includes the source files, final fit settings and compact tables. Its `README.md` gives extraction, software versions and run commands, including how to retrieve the original aircraft files from their revision names and checksums in `flight-files.csv`. Run the parcel with Python 3.12 and Particula revision `aa63a33466`. The numerical optimizer runs on CPU. The study used double-precision Warp vapor exchange on an RTX 5060 for the final GPU replays. [Download the replay archive](../../../../website/public/study-data/williams-flats-smoke/replay.zip)

| Result to reproduce | Calculation in the archive | Saved data used for display |
| --- | --- | --- |
| Saide et al.’s heater reference | `paper-reference/reference.py` reconstructs the hot comparison from the flight spectra. The supplement supplies the warm observations and the authors’ modeled points. | `paper-reference/reference-comparison.csv` and `aging-chemistry/observations/s9.csv` |
| Elemental ratios and two heater fractions | `aging-chemistry/parcel.py` and `exchange.py` advance the parcel and heater branches. `fit.py` defines the residuals. `hydrogen_fit.py` and `hydrogen_results.py` fit and summarize the H:C scenarios. `composition_table.py` assembles the plotted summaries. | `composition.csv` contains the plotted quartiles and refit intervals. `aging-chemistry/rich-family/ox-intervals.csv` gives the two training designs. |
| Six calibration bands and native optical spectra | Run `size_distribution.py` for the bands and `native_spectra.py reference` and `native_spectra.py ensemble` for the native channels from `aging-chemistry/`. | `size-distribution.csv`, `native-reference.csv`, `native-ensemble.csv` and `native-peaks.csv` |
| Process and heated-residue controls | Run `aging-chemistry/replay_controls.py` to compare the fitted chemistry cases and the hot-heater breakup scenarios. | `aging-chemistry/results/fit-summary.csv` and `aging-chemistry/results/residence.csv` |
| Cloud activation and humidity growth | In `aging-chemistry/`, run `python bat_ccn.py`. It applies BAT water uptake and Köhler activation to the fitted sizes and compositions. | `rich-family/bat-ccn.csv` within that directory. Draw −1 is the nominal case, and draws 0–31 carry the paired uncertainty. |

For a short numerical check, the archive’s nominal CPU replay should give an aged hot volume fraction of 0.196 and cumulative uptake of 0.017 µg per standard m³ per ppbv excess CO. To compare another fit with the aircraft, preserve the same window selection, background subtraction and optical channel response. Those choices determine which part of a modeled change in particle mass the heater could observe. [Redraw the three comparisons](compare.py)
