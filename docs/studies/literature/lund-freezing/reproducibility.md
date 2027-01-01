# Reproduce the Lund freezing and entrainment comparisons

The author observations are event times in repeated freeze–thaw assays. The cloud profiles come from published intercomparison specifications. The ice, particle tracks and water fields in the cloud figures are outputs of the prescribed-flow simulations. To inspect the main result, start with the three-row table. Each row gives the mean six-hour event concentrations for fresh inflow and both controls, followed by the paired differences and their 95% intervals in events per litre of cloud air. [Download the baseline table](https://github.com/uncscode/particula/blob/main/docs/data/lund-freezing/entrainment-baselines.csv) · [Return to the study](index.md)

## Find the two M-PACE points in Figure 2

Open `paired.csv` in the [figure tables](https://github.com/uncscode/particula/blob/main/docs/data/lund-freezing/figure-tables.zip). Select `sky=mpace`, `source=MineralDust` and `metric=primary`. Keep `grid=10` (10 × 10 cells) and `abundance=equal`. Both comparisons use eight pairs and the same fresh mean, 0.122244 events L⁻¹, in `value`.

- For `comparison=old_dust`, the open top admits survivor-like aerosol. Subtracting `control` (0.081121) gives **+0.04112 events L⁻¹**.
- For `comparison=closed`, the control rises to 0.134036. The difference becomes **−0.01179 events L⁻¹** using full precision.

Plot `delta` at the center of each interval and use `lo` and `hi` as the endpoints. For the closed comparison these run from −0.01664 to −0.00694 events L⁻¹. The other `paired.csv` in the [supporting archive](https://github.com/uncscode/particula/blob/main/docs/data/lund-freezing/supporting-tables.zip) also includes the `grid=40` case. Its two-pair interval crosses zero on the [finer grid](cloud-sensitivity.md#spatial-refinement-preserved-the-isdac-loss).

## Trace each figure to its inputs

| Result | Observations or model | Files used to reproduce it |
| --- | --- | --- |
| Figure 1 and the short-hold supplement | Jakobsson et al.’s raw events and Tables 3 and 4, short-hold fits and overnight forecasts | `fetch_inputs.py` retrieves and verifies the four inputs. `study.py` reads the wells, fits the rates and scores the overnight records. `figures.py` draws the reference curves. |
| Synthetic two-hour exchange | Conditional activity of wells still liquid at hold entry or at two hours | `challenges.py`, `landmark.py`, `uncertainty.py`, `duration.py` and `refinement.py` test the fits. `boxes.py` runs the CUDA pulse experiments. |
| Reference-eddy histories, tagged tracks and Animation 1 | Water transport on the Particula grid and particle histories in a prescribed circulation | `cloud-eddy/cloud.py` configures the flow. `physics.py` advances particles and phase. `analyze.py` compares outcomes and draws the static figures. `animate_eddy.py` renders the movie from the recorded track run. |
| Figure 2, the graphical abstract and alternative aerosol sources | Matched seeds for fresh and survivor-like inflows or a closed top | `cloud-sources/campaign.py` sets up the comparisons. `loading.py` translates Table 1 into well equivalents per litre. `summarize.py` pairs runs and constructs intervals. `replot.py` draws Figure 2 and calls the source and cloud figure routines. |
| Figure 3 and the mineral and moisture comparisons | Prescribed ISDAC and M-PACE profiles, source-dependent freezing, one-way exchange and water supply | `isdac.py` and `mpace.py` initialize the profiles. `minerals.py` implements the active-site fits. `unsteady.py` supplies the variable circulation. `plots.py` renders the moisture and mineral panels. |

The numerical archive contains the plotted values, the sample-averaged forecast curves, tagged paths used in the static panel, and the completed run configurations. The source guide gives commands for redrawing all eleven static figures from those values, checking the author files, and replaying selected or full CUDA calculations. Each measurement can be retrieved from its author or journal. The same procedure reconstructs the simulation histories and movie. [Compact figure tables](https://github.com/uncscode/particula/blob/main/docs/data/lund-freezing/figure-tables.zip) · [Numerical results and run settings](https://github.com/uncscode/particula/tree/main/docs/data/lund-freezing) · [Model, plotting code and replay commands](https://github.com/uncscode/particula/tree/main/studies/lund-freezing) · [Original Lund study](https://doi.org/10.5194/acp-22-6717-2022) · [Author event archive](https://web.nateko.lu.se/vp/inp_raw_data.tar)
