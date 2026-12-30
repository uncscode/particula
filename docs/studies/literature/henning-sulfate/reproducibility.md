# Reconstruct the activation scans and sulfate limits

The [hill-cloud comparison](index.md) asks whether the measured shift in activation requires additional nitrate. The sulfate-only fit needs fewer particles with large gains when we minimize their number instead of maximizing added nitrate. The replay compares these objectives, imposes a 72% limit on individual gains and tests how much the result depends on counter settings.

## Trace the observations

The [source archive](../../../../website/public/study-data/henning-sulfate/source-data.zip) contains two transcriptions from *Atmospheric Chemistry and Physics* articles under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). We abbreviated column labels, selected the matching periods and converted Central European Summer Time to UTC by subtracting two hours.

- In `table2.csv`, [Henning et al. (2014), Table 2](https://doi.org/10.5194/acp-14-7859-2014) give the cloud (FCE) and clear (NCE) scan counts `n` by supersaturation `ss` in percent. The upwind and downwind means and standard deviations are dry diameters in nm. Columns `ku` and `kd` give dimensionless mean hygroscopicity κ. We use the table throughout. The plotted 0.10% cloud series in Figure 3 has 19 markers for 18 tabulated pairs. Without individual scan records we cannot resolve the discrepancy or repeat the paired significance tests.
- In `windows.csv`, match Henning Table 1 with [Tilgner et al. (2014), Tables 3 and 5](https://doi.org/10.5194/acp-14-9105-2014) by event and endpoints. Intersect each cloud interval with the sulfur sample from `i0` to `i1` in [Harris et al. (2014), Tables 3 and 5](https://doi.org/10.5194/acp-14-4219-2014). Blank entries indicate no matching filter. The `mixed_pct` range describes sulfate addition relative to original sulfate in the fine mixed class. Overlap measures possible simultaneous collection. It gives no timing for individual scans.

## Redraw the comparison offline

From the repository root, run the [plot script](../../../../studies/henning-sulfate/replot.py) with both archives in their original locations. The [figure archive](../../../../website/public/study-data/henning-sulfate/figure-data.zip) contains fitted diameters and widths in nm, the fraction of particles at each sulfate gain and the salt budgets. In `budget.csv`, both additions use total initial dry volume. Only `relative_gain` uses initial ammonium sulfate volume. The gallery artwork uses the 0.20% result with zero added nitrate and the fewest large sulfate gains, rounded to tenths of a nanometre.

```bash
python studies/henning-sulfate/replot.py
python -m scripts.render_literature_tocs henning-sulfate
```

## Repeat the population search

Use Particula 0.5.0 from revision `b4f5420da155837965083e2ed409dd3f8899fb8b` with the study files present. The CPU calculation uses Python 3.12, NumPy 2.3.4, SciPy 1.16.2 and Polars 1.32.0. Plotting uses Matplotlib 3.10.7 and Pillow. The [simulation](../../../../studies/henning-sulfate/simulate.py) replaces the figure archive after the population fits and capped searches finish (a few minutes on one CPU core). Alternative solver versions can select different populations.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python studies/henning-sulfate/simulate.py
python studies/henning-sulfate/replot.py
```

### Move particles before fitting the counter

Start with a lognormal number distribution with median parameter 115 nm and geometric standard deviation 1.55. Truncate at 55 and 270 nm. Integrate number in 84 equal log intervals and assume uniform number per log diameter inside each interval. Weight volume by the bin mean of diameter cubed. Each bin contains a mixture of nine salt fractions from 3 to 98% by volume. Half the initial salt volume is ammonium sulfate and half is ammonium nitrate. Organics occupy the rest.

Assign sulfate gains of 0, 40, 72, 150 or 300% and extra ammonium nitrate of 0 or 12% of starting particle volume. Keep particle number fixed. Increase diameter by the cube root of the final to initial volume ratio. Mix κ by dry volume using 0.61 for ammonium sulfate, 0.67 for ammonium nitrate and 0.10 for organics following [Wu et al. (2013)](https://doi.org/10.5194/acp-13-7983-2013). Particula’s `get_kappa_kohler_critical_dry_diameter` takes a saturation ratio of 1 + supersaturation in percent divided by 100 and a Kelvin length of 2.10 × 10⁻⁹ m. Multiply the result in metres by 10⁹ to obtain nm.

For each scan size, integrate a Gaussian selection function in log diameter with standard deviation 0.045. Divide the selected number above the critical diameter by the total selected number. Fit a cumulative normal curve with unit plateau by equal-weight least squares from 72 to 240 nm. The fitted centre gives the midpoint.

### Test which assumptions allow a match

The first linear program maximizes extra ammonium nitrate while matching the incoming scan and both downwind histories. Suppress only the added nitrate in the sulfate comparison. Constrain total sulfate gain to 23–72%. Limit changes in each composition fraction across adjacent bins to four times the log bin width. At 4 nm intervals and 2 nm to either side of each target, keep activation within ten percentage points of a reference curve with standard deviation 12% of the target. Require the transition from at most 49% to at least 51% inside that bracket. Additional constraints limit changes in signal, slope and plateau. These are modeling choices.

For the individual 72% cap, cross 64 and 84 bins with sulfate shares of 35, 50, 70 and 85% of initial salt volume and plateau score tolerances of 0.004 and 0.015. All 16 programs report infeasibility. Setting every nitrate addition to zero makes the two downwind histories identical. Infeasibility therefore also excludes a sulfate-only fit under these exact constraints. Matching only the observed means would impose fewer constraints.

The sensitivity case uses 74 bins, seven salt levels, both 35 and 90% sulfate shares, a twelve-point curve allowance and a plateau score tolerance of 0.008. Infer κ from each clear downwind midpoint, then find the supersaturation that would give the clear upwind midpoint at that κ. Move the cloud downwind setting halfway toward that value. The original nominal design requires at least 95% activation at scan sizes of 252–270 nm on the lowest channel at both stations. The sensitivity design applies this additional constraint only upstream. Keeping that same upstream-only rule, rerun it with both counters at the nominal settings. The linear program then becomes infeasible. This sensitivity does not establish a calibration error in the field.

### Change the objective without changing the counter

For Table 3 use the nominal 84 bins, equal initial salt volumes and plateau score tolerance 0.004. The original objective maximizes the added ammonium nitrate volume. For each alternative, minimize the sum of the number weights assigned to gains above 72%. Require added ammonium nitrate of at least 11.79%, 11.70% or 11.00% of the initial dry volume, or disable all paths with any nitrate addition. The first floor rounds the original optimum down to two decimal places. The others relax it progressively.

The optimizer enforces linear constraints on the scans. We then independently refit the curves and check the 2 nm tolerance. A minimum under these constraints is conditional on the discrete model. In particular, the next available gain above 72% is 150%. The search says nothing about how many particles might gain 73% if intermediate values were available.

In the archive, `nominal` and `offset` identify the two nitrate-maximizing fits. For the other rows, the suffix of `low_tail_` gives the nitrate floor as a fraction, with zero indicating no addition. In `allocation.csv` each row gives shares of the whole population’s number, initial sulfate and new sulfate. Split each incoming bin at 100 nm by integrating uniform number per log diameter for counts and diameter cubed against that same distribution for sulfate. Each column sums to one per population. At fixed composition and density, a fractional increase in ammonium sulfate volume gives the same fractional increase in sulfate mass.

For the nitrate-maximizing fit, particles above the 72% gain threshold that started below 100 nm account for 11.0% of all new sulfate. Those starting at or above 100 nm account for 52.0%. For the zero-addition fit that minimizes large gains, the corresponding shares are 0.7% and 8.2%. The split uses incoming sizes so that growth across 100 nm cannot change group membership.

### Check the fitted midpoints

Read `fits.csv` by case, stage, nominal supersaturation, classifier width, scan step and window. Compare the two downwind histories at matching settings. At 0.5 nm spacing, test log widths of 0.030, 0.045 and 0.060. In addition to the main window, include all points from 25 to 300 nm with at least 1% of peak signal, first fixing the plateau and then fitting it between 0.65 and 1.15. With a free plateau the centre marks half the fitted plateau.

For example, to recover [Table 2](index.md#the-same-sulfate-addition-can-hide-extra-nitrate) at 0.20%, filter `fits.csv` to `case = nominal`, `ss_pct = 0.2`, `width = 0.045`, `step_nm = 0.5` and `window = core`. Read `centre_nm` across the three stages.

| Stage | Fitted midpoint (nm) | Measured target (nm) |
| --- | ---: | ---: |
| `incoming` | 122.84 | 122.89 |
| `sulfate` | 101.82 | 101.46 |
| `both` | 101.79 | 101.46 |

The downwind fits differ by only 0.03 nm, yet both sit more than 0.3 nm above the measured mean. To check the gallery figure, change only the case filter to `low_tail_0.0000` and read the `sulfate` row. Its midpoint rounds to 101.5 nm at the precision of the figure.

For the two nitrate-maximizing populations, the largest separation across these fits is 0.80 nm at nominal settings and 0.94 nm in the offset case. The largest miss from a measured mean is 1.00 and 1.88 nm, respectively. Reducing the main scan step from 0.5 to 0.125 nm changes every fitted centre by less than 0.001 nm. That checks the scan spacing for the selected populations. It leaves the choice of population unresolved.

## Verify the downloads

Compare the SHA-256 digests of the two archives before rerunning the solver.

- Source data — `e84b73dd4a30a6f539c5f55c5b8e03fb82a8a768b01e762c7622c0d02576b6dc`
- Figure data — `9b8f11febfba9239b8370b8318a2bbc0e7e3f6aa8939a1e2f06c0d560cb0950b`
