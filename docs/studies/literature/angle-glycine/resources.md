# Data, model sources and figure guide

The source measurements come from one 82-minute nitrate–glycine droplet, reference solutions and separate control droplets. The published Figure 4a contains five averaged spectra. Figure 4b supplies selected peaks at band-specific times. The supporting workbook also contains the size and refractive-index records from supplementary Figure S5. Using peaks with matching timestamps matters because resonance screening removes different bands at different times. [Angle and Grassian (2023)](https://doi.org/10.1039/D2SC06994F) · [Supporting information with attached workbook](https://www.rsc.org/suppdata/d2/sc/d2sc06994f/d2sc06994f1.pdf)

## Replot the two central comparisons

The [Raman replay](raman_replay.py) reads the four archived tables, calculates the observed percentage changes and compares the switch and bypass under matched optical geometry. Its small data bundle includes SHA-256 checksums and units. It runs on CPU. [Download the four Raman tables](../../../../website/public/study-data/angle-glycine/raman-signals.zip)

## Trace the figures to the calculations

The analysis download includes the model source and the final numbers plotted in all nine figures. After extracting it, run `python replot.py figures` to redraw every panel on CPU with NumPy, pandas, Matplotlib and Pillow. The script compares the rendered pixels with the published images. To repeat the full calculation, the README gives the pinned Particula revision, checksummed author inputs and six calculation stages. [Download the model and figure inputs](../../../../website/public/study-data/angle-glycine/analysis.zip)

| Study comparison | Calculation under `model/` | Published figure inputs under `figure-data/` |
| --- | --- | --- |
| Initial inventory and pH | `study.py` and `predict.py` reconstruct the proton budget. `spectral-fit/` fits the spectra and reference solutions. | `inventory/` contains the paired observations, pH windows and inventory bounds. |
| Parent-droplet drying | `parent-evaporation/drying.py` evolves water and nitric acid exchange. | `drying/` contains the displayed radius and nitrate trajectories. |
| Reaction pathways | `aiomfac-reactions/thermo/` supplies activities and `aiomfac-reactions/pathways.py` fits rates. | `kinetics/` contains the measured bands and three fitted trajectories. |
| Same-droplet optics | `raman-optics/paths/` and `field/` inside `raman-optics/` infer resonance positions and calculate internal fields. `phase_scan.py` in that folder regenerates the 13,068-case search. | `spectra/` contains measured and predicted spectra. `optics/` contains the screened ratios, central prediction and closest joint fit. |
| Chemistry and optics together | `process-closure/exact.py` and `product_fit.py` in the same directory fit endpoint processes. | `process/` contains the observed ratios and selected fits. |
| Proposed Raman tests | `process-closure/variations/raman-tests/` holds the switch, crossing and peptide calculations, including the digitized peptide reference. | `gas/`, `crossings/` and `peptide/` contain the plotted switch contrasts, resonance histories and recovery fractions. |

## What was verified

Particula 0.4.1 at revision `930723254d4bb6bbb94d4301aa50f83af3c6349d` supplied the optical and AIOMFAC reference calculations. The Particula analysis used an NVIDIA GeForce RTX 5060 for its CUDA comparisons, with CPU calculations for equilibrium checks, spectral fits and numerical references. The optical extension reproduced 54 products, the process comparison 11, and the three Raman design tests 23. These checks establish reproducibility of the calculations. Unknown transfer of the glycine activity and Raman response between mixtures remains a scientific limitation. The bulk peptide reference supplies relative band shapes; its absolute intensity relative to glycine in the trapped mixture was varied. [AIOMFAC parameterization](https://doi.org/10.5194/acp-11-9155-2011) · [Peptide reference experiment](https://doi.org/10.1002/anie.202409788)
