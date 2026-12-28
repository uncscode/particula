---
description: Turn an aerosol state into expected signals, simulated instrument readings and a calibrated comparison of process models.
---

# Predict what an experiment can distinguish

Start with a process and a quantity the experiment records. The example below follows a dilution experiment from a native aerosol state to a concentration reading. The expected concentration has a physical check: after 20 seconds at a dilution rate of 0.01 s⁻¹, about 82% of the initial concentration remains. Independent preparations and instrument errors determine the scatter around that prediction.

## Choose what the instrument sees

Here the chamber contains two dry size bins and a passive gas. The first channel counts all represented particles. The second counts the particles whose volume-equivalent diameters fall in a specified band. Both are reported in cm⁻³. The size-band response assumes ideal classification. A measured transfer function can replace it in the same interface.

```python
import numpy as np
import particula as par
from particula import experimental_design as ed

particles = par.particles.create_particle_data_from_radii(
    radii=[25, 75], radius_units="nm", concentration=[300, 200],
    concentration_units="1/cm^3", distribution_type="discrete",
)
state = par.Aerosol(
    particles=particles,
    gas=par.gas.GasData(["air"], np.array([0.029]), np.array([[1.0]]),
                        np.array([False])),
    environment=par.gas.EnvironmentData([298.15], [101325.0], [[0.0]]),
)
def band_concentration(aerosol):
    spectrum = par.particles.get_particle_number_spectrum(
        aerosol.particles, [100e-9, 200e-9]
    )
    return spectrum.bin_number_density[0, 0] * 1e-6

responses = [
    ed.StateResponse("total", "cm^-3", ("particles",),
                     lambda a: a.particles.number_density[0] * 1e-6),
    ed.StateResponse("band", "cm^-3", ("particles",), band_concentration),
]
process = par.dynamics.Dilution(par.dynamics.DilutionStrategy(0.01))
windows = [[0, 0], [4, 6], [9, 11], [20, 20]]
expected = ed.predict(state, process, windows, responses, time_step=0.5)
np.testing.assert_allclose(expected.values[-1], np.array([500, 200]) * np.exp(-0.2))
```

The middle readings average the response over finite exposures. Each boundary falls on a numerical step. Reduce the timestep to check the exposure average. A state callback receives a detached snapshot, including a download when the simulation runs on Warp. For equilibrium CCN concentration or bulk extinction, use `equilibrium_ccn_response` or `extinction_response` with a native observer configuration. They reduce the live state before transfer. The [activation example](../studies/examples/experimental-design/activation.py) adds DMA selection, droplet growth and optical detection to describe a finite-residence counter.

## Draw preparations and measurements

The illustrative instrument below has correlated reading errors and a campaign-wide calibration offset. A new preparation varies the initial abundance in both size bins. The `realize` callback can also return a different configured process to propagate uncertainty in a rate or material property. Run identities keep the same experiment reproducible when a campaign is split across batches.

```python
instrument = ed.InstrumentUncertainty(
    expected.names,
    reading_cov=[[9, 2], [2, 4]],
    campaign_cov=[[16, 4], [4, 4]],
)
def prepare_run(initial, configured_process, rng):
    initial.particles.population *= rng.lognormal(0, 0.04)
    return initial, configured_process

run = ed.simulate_experiment(
    state, process, windows, responses, instrument, time_step=0.5,
    seed=26, campaign_id=0, run_id=2, realize=prepare_run,
)
```

`run.expected` contains the noiseless response of that preparation. `run.observed` contains the corresponding simulated readings. Change `run_id` to draw another preparation with the same calibration, or `campaign_id` for a new calibration. The covariance entries above have units (cm⁻³)². A Poisson channel can use `counts_per_unit` to convert its physical signal to expected counts per exposure. Specify resolution and detection limits in the reported channel units. Values below threshold carry an explicit censoring flag. The Gaussian fit below skips missing values. If nondetections help distinguish processes, retain the flags and use a censored likelihood, as in the [evaporation experiment](../studies/examples/experimental-design/evaporation.py). A decision rule that drops nondetections must repeat that deletion during calibration and validation.

### Estimate reading noise with paired repeats

To adapt the illustrative covariances, measure a stable reference twice per
pair with the same calibration and both channels. Collect independent pairs
at the signal level and exposure duration planned for the experiment. Form
one two-channel difference per pair, keeping the channels in `expected.names`
order. If the two readings have independent errors of equal covariance, the
covariance of their difference is twice the single-reading covariance.
For arrays `first` and `second` shaped (pairs, channels), use
`np.cov(second - first, rowvar=False) / 2` to estimate `reading_cov`.

The shared additive calibration offset cancels within each pair. For the
total channel above, a reading variance of 9 (cm⁻³)² predicts a standard
deviation of about 4.24 cm⁻³ between two readings of the same reference.
Estimating `campaign_cov` also requires reference measurements across
independent calibrations. A changing reference or serially correlated
readout would change the paired-difference estimate.

## Fit the competing processes to the same readings

Compare two candidate dilution rates while fitting the same uncertain initial abundance. The final point is held out. Since all four readings share one calibration, include that covariance between times when scoring the fit. Its contribution persists across repeated readings.

```python
def candidate(rate):
    dynamics = par.dynamics.Dilution(par.dynamics.DilutionStrategy(rate))
    base = ed.predict(state, dynamics, windows, responses, time_step=0.5)
    def with_abundance(parameters):
        return ed.Signals(base.schedule, base.names, base.units,
                          base.values * parameters[0])
    return with_abundance

reading = np.array([[9, 2], [2, 4]])
calibration = np.array([[16, 4], [4, 4]])
n = len(windows)
covariance = np.kron(np.eye(n), reading) + np.kron(np.ones((n, n)), calibration)
heldout = np.zeros((n, 2), dtype=bool)
heldout[-1] = True
fits = ed.fit_observations(
    run.observed, {"slow": candidate(0.01), "fast": candidate(0.025)},
    covariance=covariance, starts=[[0.95], [1.05]], bounds=([0.5], [1.5]),
    heldout=heldout,
)
loss_difference = fits["fast"].heldout_score - fits["slow"].heldout_score
```

The signed score favors slow dilution when positive. For a prespecified change in concentration between two readings, use `signal_contrast` with weights −1 and +1. It reports the change in cm⁻³ and propagates the joint covariance to its interval. Predictions and residuals follow the observed channel order and units. A positive residual means the model overpredicts that reading. Inspect the fitted scale and its local covariance alongside these differences. With a joint covariance the held-out score conditions on the training residuals at the fitted parameters. Repeating the fit in every simulated experiment propagates uncertainty from estimating those parameters to the decision frequencies. To work with measured scalar channels, `Signals.from_measurement(measurement, schedule=windows, columns=...)` retains their declared output units and missing readings. Match their channel names, units and exposure times in the model. Import and quality-check scans first. [Instrument measurement guide](data-model/measurements.md)

### Check whether the readings resolve the fitted parameters

A good fit can leave several parameter combinations equally plausible.
For example, if a third counter always predicts the sum of two others,
it cannot resolve a third unknown bin concentration. Check
`fits["slow"].parameter_covariance` before using it. A value of `None` means
the prediction was fixed, a bound was active, the training data did not
resolve all directions numerically or the covariance could not be represented
with finite entries and positive variances.

The fit and covariance calculation use the full training covariance.
The rank check uses the original channels because rounding occurs before
the solver combines correlated readings. When undoing the whitening, it
treats entries within the estimated rounding error of the matrix product
as zero. It then estimates precision separately for each reading.

1. Scale each Jacobian column by `max(1, abs(parameter))` to match the
   nominal scales of the solver's two-point finite differences.
2. Divide each row by the largest of the reading's marginal standard
   deviation, the sum of its absolute observation and a residual bound,
   the largest absolute product of an unscaled derivative and its
   fitted parameter, and a rounding scale for reversing the whitening.
   The standard deviation sets a floor so a blank
   reading cannot amplify roundoff by dividing by a near-zero signal.
   For the bound, multiply the absolute entries of the Cholesky factor
   by the absolute whitened residuals. This keeps correlated components
   from cancelling out of the precision estimate.
   For the rounding scale, take the largest estimated matrix product
   error after column scaling and divide it by the square root of
   float64 epsilon. This keeps cancellation from a high-gain channel
   within the rank tolerance even when a smaller signal remains.
3. Rescale columns with a peak absolute entry above one to a peak of one.
   To break exact ties, orient each nonzero row so its first nonzero
   entry is positive and sort the rows by their scaled entries.
   Use pivoted QR on the transpose to select one row per parameter, each
   time favoring the reading with the largest remaining independent
   response. Repeated totals then cannot overwhelm a single reading that
   separates two bins. All training readings still contribute to the fit
   and to the reported covariance.

For `p` parameters the smallest singular value of the selected rows
must exceed `32 * sqrt(p * np.finfo(float).eps)` times the larger of one and
the largest singular value. The factor of 32 is a conservative margin for
rounding and the error of approximating a curved response with a two-point
difference. A weak signal can fall below this cutoff even when its effect
is mathematically distinct. Increasing the assumed measurement errors can
also move a weak response below the cutoff. For correlated readings,
reordering channels changes the Cholesky factor and can change the residual
and rounding bounds. Parameter order can also affect how ties are broken. A weak
direction near the cutoff can therefore change classification.

Undoing the whitening can itself lose precision when channels have very
different gains. Before solving for the covariance, Particula also checks
the triangular factor of the full whitened Jacobian at machine precision.
It divides each column by its peak absolute entry for this check alone.
Even independent readings can fail this check when their precisions
differ by a factor approaching the limits of float64 arithmetic.

Conversely, a finite covariance can miss exact redundancy. For example,
consider two readings that depend only on the sum of two parameters.
If one reading is the squared deviation of that sum from a target, its
derivative vanishes at the target. A two-point difference still measures
some curvature. Small assumed errors can make this numerical artifact
look significant in the rank check. Cancellation inside a model and noisy
evaluations can also hide redundancy. Check known parameter dependencies
directly before interpreting an uncertainty estimate.

Try fitting dimensionless parameters near one if the scales differ widely.
Changing units can affect the decision, especially when fitted values cross
the scale floor of one. For a parameter much smaller than the difference
step, curvature can bias the estimated covariance itself. A returned
covariance uses the original fit units. Its diagonal entries are variances
in squared parameter units.

## Choose the design

One held-out comparison cannot establish the power of a design. Generate fresh campaigns under both processes and repeat the full fit and scoring rule. Use `evaluate_designs(designs, simulate_scores, campaigns=..., seed=..., alpha=...)` to compare named settings. Its callback receives settings, generating truth, the number of independent campaigns, and a random generator. It returns one signed score per campaign.

If you already have scores, pass three independent samples to `calibrate_test`.
Use the first null sample to set the cutoff. Use fresh null and alternative
campaigns to estimate the false-positive rate and power, respectively. Save
the calibration scores for `monte_carlo_pvalue` if you need to report a
p-value for a measured score.

### How many validation campaigns support the decision?

Suppose you require at least 80% power and at most 5% false positives.
An estimated power of 85% and a false-positive rate of 3% clear both targets.
Whether the intervals also clear them depends on how many independent
campaigns support each estimate.

The two entries below represent the same design at different simulation
budgets. These artificial scores encode decision counts for illustration.
In a study, simulate and refit each campaign independently. Duplicating
scores from a smaller run would understate uncertainty.

```python
calibration_scores = np.arange(99)  # cutoff of 94 at alpha=0.05
results = {}
for count in (100, 1000):
    null_scores = np.repeat([0, 100], [97 * count // 100, 3 * count // 100])
    alt_scores = np.repeat([0, 100], [15 * count // 100, 85 * count // 100])
    results[str(count)] = ed.calibrate_test(
        calibration_scores, null_scores, alt_scores, alpha=0.05
    )

limits = dict(target_power=0.80, maximum_false_positive_rate=0.05)
assert ed.qualifying_designs(results, **limits) == ("1000",)
assert ed.qualifying_designs(results, use_intervals=False, **limits) == (
    "100", "1000"
)
```

By default, `qualifying_designs` checks the lower power bound and the upper
false-positive bound of separate 95% Wilson intervals at the fixed cutoff.

| Campaigns per validation group | Lower power bound | Upper false-positive bound | Decision |
| --- | --- | --- | --- |
| 100 | 76.7% | 8.5% | Neither bound clears its target |
| 1,000 | 82.7% | 4.3% | Both bounds clear their targets |

The larger simulation narrows uncertainty about the rates. It leaves the
physical experiment unchanged. If the point estimates look promising but
the bounds miss the targets, plan a larger independent validation before
changing the instrument or sampling schedule.

## Apply the comparison to chamber experiments

The [paired-size collision example](../studies/examples/experimental-design/coagulation.py) works through the choice between extra chamber preparations and tighter calibration. The [power and significance theory](../theory/methods/experimental-design.md) explains how to interpret an experiment in which both processes still fit.

For a seeded-chamber chemistry fit, use a channel covariance per reading and pass `**observations.chamber_inputs(reading_covariance)` when constructing a `ChamberReplay`. This binds the names, units, exposure intervals and masks to the device likelihood. It treats different readings as conditionally independent. Represent campaign-wide drift there with a shared fitted calibration parameter and independently constrained bounds. The full cross-time covariance in the dilution example belongs to `fit_observations`. The [pulse-and-purge experiment](../studies/examples/experimental-design/chemistry.py) shows how to supply an external Warp response and share fitted reaction rates across experiments.

With `fit_experiments`, a gradient fit stays on the device when all experiments are chamber replays on the same Warp device. You can also fit a chamber replay together with a host `ExperimentLoss` in either order. The host optimizer then collects each chamber loss and gradient for every evaluation. Selecting finite differences with `gradient=False` also uses the host optimizer.
