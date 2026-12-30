# particula.experimental_design

*module*

Predict aerosol observations and compare process-discrimination designs.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/__init__.py#L1-L1)

## particula.experimental_design.CandidateFit

*class* · *dataclass*

```python
class CandidateFit
```

Re-exported from: `particula.experimental_design.inference`

One converged model fit; scores are half squared whitened residuals.

parameter_covariance is a local linear approximation conditional on the
specified measurement covariance. It is None for fixed predictions,
active bounds, a numerically rank-deficient training Jacobian or
unrepresentable covariance (see fit_observations).
Predictions and residuals follow the observed schedule, channel order
and units. Residuals are predicted minus observed and are NaN wherever
the observation is missing.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L14-L33)

### particula.experimental_design.CandidateFit.converged_starts

*attribute* · *instance attribute*

```python
converged_starts: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L33-L33)

### particula.experimental_design.CandidateFit.heldout_score

*attribute* · *instance attribute*

```python
heldout_score: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L32-L32)

### particula.experimental_design.CandidateFit.parameter_covariance

*attribute* · *instance attribute*

```python
parameter_covariance: np.ndarray | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L28-L28)

### particula.experimental_design.CandidateFit.parameters

*attribute* · *instance attribute*

```python
parameters: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L27-L27)

### particula.experimental_design.CandidateFit.predicted

*attribute* · *instance attribute*

```python
predicted: Signals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L29-L29)

### particula.experimental_design.CandidateFit.residuals

*attribute* · *instance attribute*

```python
residuals: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L30-L30)

### particula.experimental_design.CandidateFit.train_score

*attribute* · *instance attribute*

```python
train_score: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L31-L31)

### particula.experimental_design.CandidateFit.__init__

*method*

```python
def __init__(parameters: np.ndarray, parameter_covariance: np.ndarray | None, predicted: Signals, residuals: np.ndarray, train_score: float, heldout_score: float | None, converged_starts: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L0-L0)

## particula.experimental_design.InstrumentUncertainty

*class*

```python
class InstrumentUncertainty
```

Re-exported from: `particula.experimental_design.uncertainty`

Model a named set of channels in the units of their predictions.

Covariances are additive, in products of channel units. Reading errors
vary per exposure, run offsets are shared across its exposures, and
campaign offsets persist across runs with the same campaign identity.
campaign_gain_cov is fractional gain covariance applied before counting.
counts_per_unit converts signals to expected counts, per channel or per
exposure and channel. Zero disables counting for that entry.
resolution is the rounding increment in output units (zero disables).
detection_limit censors values strictly below threshold after digitization.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L47-L169)

### particula.experimental_design.InstrumentUncertainty._counts

*attribute* · *instance attribute*

```python
_counts = self._count_factors(counts_per_unit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L85-L85)

### particula.experimental_design.InstrumentUncertainty._factors

*attribute* · *instance attribute*

```python
_factors = tuple((covariance_factor(cov, len(self.names)) for cov in (campaign_cov, run_cov, reading_cov)))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L80-L83)

### particula.experimental_design.InstrumentUncertainty._gain

*attribute* · *instance attribute*

```python
_gain = covariance_factor(campaign_gain_cov, len(self.names))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L84-L84)

### particula.experimental_design.InstrumentUncertainty._limit

*attribute* · *instance attribute*

```python
_limit = _vector(detection_limit, len(self.names), -np.inf)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L87-L87)

### particula.experimental_design.InstrumentUncertainty._resolution

*attribute* · *instance attribute*

```python
_resolution = _vector(resolution, len(self.names), 0.0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L86-L86)

### particula.experimental_design.InstrumentUncertainty.names

*attribute* · *instance attribute*

```python
names = tuple(names)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L73-L73)

### particula.experimental_design.InstrumentUncertainty.__init__

*method*

```python
def __init__(names, *, reading_cov=None, run_cov=None, campaign_cov=None, campaign_gain_cov=None, counts_per_unit=None, resolution=None, detection_limit=None)
```

Validate and factor the covariances once per instrument design.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L60-L91)

### particula.experimental_design.InstrumentUncertainty._count_factors

*method*

```python
def _count_factors(factors)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L93-L105)

### particula.experimental_design.InstrumentUncertainty.observe

*method*

```python
def observe(expected, *, seed, campaign_id=0, run_id=0)
```

Draw a run independently of batch size and traversal order.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L107-L169)

## particula.experimental_design.ObserverResponse

*class* · *dataclass*

```python
class ObserverResponse
```

Re-exported from: `particula.experimental_design.prediction`

Scalar channel from an existing observer bound to one simulation.

bind(owner, exit_stack) returns (record, values). record() appends one
sample; values() flushes and returns the corresponding 1-D vector. Use
exit_stack for temporary per-realization resources. Response authors can
aggregate resident state before transfer using the owner's observer API.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L57-L74)

### particula.experimental_design.ObserverResponse.bind

*attribute* · *instance attribute*

```python
bind: Callable
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L70-L70)

### particula.experimental_design.ObserverResponse.inputs

*attribute* · *instance attribute*

```python
inputs: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L69-L69)

### particula.experimental_design.ObserverResponse.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L67-L67)

### particula.experimental_design.ObserverResponse.unit

*attribute* · *instance attribute*

```python
unit: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L68-L68)

### particula.experimental_design.ObserverResponse.__init__

*method*

```python
def __init__(name: str, unit: str, inputs: tuple[str, ...], bind: Callable) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L0-L0)

### particula.experimental_design.ObserverResponse.__post_init__

*method*

```python
def __post_init__()
```

Validate metadata before binding or advancing a simulation.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L72-L74)

## particula.experimental_design.PowerResult

*class* · *dataclass*

```python
class PowerResult
```

Re-exported from: `particula.experimental_design.power`

Rows are null/alternative truth, columns retain/reject the null.

Wilson intervals describe fresh Monte Carlo trials conditional on the
realized calibration threshold and the assumed data-generating models.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L25-L38)

### particula.experimental_design.PowerResult.false_positive_interval

*attribute* · *instance attribute*

```python
false_positive_interval: tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L37-L37)

### particula.experimental_design.PowerResult.false_positive_rate

*attribute* · *instance attribute*

```python
false_positive_rate: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L35-L35)

### particula.experimental_design.PowerResult.power

*attribute* · *instance attribute*

```python
power: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L36-L36)

### particula.experimental_design.PowerResult.power_interval

*attribute* · *instance attribute*

```python
power_interval: tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L38-L38)

### particula.experimental_design.PowerResult.table

*attribute* · *instance attribute*

```python
table: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L34-L34)

### particula.experimental_design.PowerResult.threshold

*attribute* · *instance attribute*

```python
threshold: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L33-L33)

### particula.experimental_design.PowerResult.__init__

*method*

```python
def __init__(threshold: float, table: np.ndarray, false_positive_rate: float, power: float, false_positive_interval: tuple[float, float], power_interval: tuple[float, float]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L0-L0)

## particula.experimental_design.SignalContrast

*class* · *dataclass*

```python
class SignalContrast
```

Re-exported from: `particula.experimental_design.signals`

Linear physical effect and normal interval for known covariance.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L161-L168)

### particula.experimental_design.SignalContrast.estimate

*attribute* · *instance attribute*

```python
estimate: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L165-L165)

### particula.experimental_design.SignalContrast.interval

*attribute* · *instance attribute*

```python
interval: tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L167-L167)

### particula.experimental_design.SignalContrast.standard_error

*attribute* · *instance attribute*

```python
standard_error: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L166-L166)

### particula.experimental_design.SignalContrast.unit

*attribute* · *instance attribute*

```python
unit: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L168-L168)

### particula.experimental_design.SignalContrast.__init__

*method*

```python
def __init__(estimate: float, standard_error: float, interval: tuple[float, float], unit: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L0-L0)

## particula.experimental_design.Signals

*class* · *dataclass*

```python
class Signals
```

Re-exported from: `particula.experimental_design.signals`

Expected or measured time-by-channel values in declared physical units.

A one-dimensional schedule denotes instantaneous readings. Missing observed
values use NaN. Censoring flags from simulated readings are retained in
the corresponding simulated experiment result.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L46-L133)

### particula.experimental_design.Signals.names

*attribute* · *instance attribute*

```python
names: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L56-L56)

### particula.experimental_design.Signals.schedule

*attribute* · *instance attribute*

```python
schedule: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L55-L55)

### particula.experimental_design.Signals.units

*attribute* · *instance attribute*

```python
units: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L57-L57)

### particula.experimental_design.Signals.values

*attribute* · *instance attribute*

```python
values: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L58-L58)

### particula.experimental_design.Signals.__init__

*method*

```python
def __init__(schedule: np.ndarray, names: tuple[str, ...], units: tuple[str, ...], values: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L0-L0)

### particula.experimental_design.Signals.__post_init__

*method*

```python
def __post_init__()
```

Copy inputs and validate the time and channel coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L60-L80)

### particula.experimental_design.Signals.aligned

*method*

```python
def aligned(reference)
```

Return values in reference order with matching units and times.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L82-L91)

### particula.experimental_design.Signals.chamber_inputs

*method*

```python
def chamber_inputs(covariance)
```

Bind these measurements to a native chemistry replay by name.

Pass the returned keywords to ChamberReplay along with physical
settings. Units must equal those declared by the chamber responses.
Each channel shares its row's exposure interval. For different dwell
times within one scan, supply explicit per-channel exposure starts.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L104-L117)

### particula.experimental_design.Signals.from_measurement

*method* · *classmethod*

```python
def from_measurement(measurement, *, schedule, columns)
```

Import scalar scan columns already selected in the experiment frame.

schedule supplies model-relative seconds for each recorded scan in
source row order. Use the imported profile's output units and apply
its quality policy and time alignment before selecting these rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L119-L133)

### particula.experimental_design.Signals.likelihood

*method*

```python
def likelihood(covariance)
```

Build a masked Gaussian likelihood in this object's channel order.

Supply one channel covariance matrix or one per reading. Cross-time
systematic errors require explicit nuisance parameters or a joint
covariance (see fit_observations).

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L93-L102)

## particula.experimental_design.SimulatedExperiment

*class* · *dataclass*

```python
class SimulatedExperiment
```

Re-exported from: `particula.experimental_design.uncertainty`

Pair the noiseless forecast with measured values and detection flags.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L172-L180)

### particula.experimental_design.SimulatedExperiment.campaign_id

*attribute* · *instance attribute*

```python
campaign_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L179-L179)

### particula.experimental_design.SimulatedExperiment.censored

*attribute* · *instance attribute*

```python
censored: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L178-L178)

### particula.experimental_design.SimulatedExperiment.expected

*attribute* · *instance attribute*

```python
expected: Signals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L176-L176)

### particula.experimental_design.SimulatedExperiment.observed

*attribute* · *instance attribute*

```python
observed: Signals
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L177-L177)

### particula.experimental_design.SimulatedExperiment.run_id

*attribute* · *instance attribute*

```python
run_id: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L180-L180)

### particula.experimental_design.SimulatedExperiment.__init__

*method*

```python
def __init__(expected: Signals, observed: Signals, censored: np.ndarray, campaign_id: int, run_id: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L0-L0)

## particula.experimental_design.StateResponse

*class* · *dataclass*

```python
class StateResponse
```

Re-exported from: `particula.experimental_design.prediction`

Define a scalar channel evaluated on a detached aerosol snapshot.

inputs documents the state fields used, unit labels the scalar result,
and sample(state) selects the appropriate box and species explicitly.
A Warp simulation downloads a snapshot for each sampled step if a state
response is present. CCN and extinction responses use reduced observers.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L37-L54)

### particula.experimental_design.StateResponse.inputs

*attribute* · *instance attribute*

```python
inputs: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L49-L49)

### particula.experimental_design.StateResponse.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L47-L47)

### particula.experimental_design.StateResponse.sample

*attribute* · *instance attribute*

```python
sample: Callable
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L50-L50)

### particula.experimental_design.StateResponse.unit

*attribute* · *instance attribute*

```python
unit: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L48-L48)

### particula.experimental_design.StateResponse.__init__

*method*

```python
def __init__(name: str, unit: str, inputs: tuple[str, ...], sample: Callable) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L0-L0)

### particula.experimental_design.StateResponse.__post_init__

*method*

```python
def __post_init__()
```

Require named inputs for user-defined signals.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L52-L54)

## particula.experimental_design.calibrate_test

*function*

```python
def calibrate_test(calibration_scores, null_scores, alternative_scores, *, alpha=0.05)
```

Re-exported from: `particula.experimental_design.power`

Calibrate a one-sided Monte Carlo test and validate it on fresh draws.

Supply independent groups of scalar campaign scores with large values
favoring the alternative. Include all fitting, channel selection and
search within each campaign score. Under exchangeable null draws the
order-statistic rule bounds the unconditional rejection probability by
alpha in exact arithmetic. At a rank boundary, rounding before the floor
can differ from comparing a computed p-value directly to alpha.
For the plus-one rank see Phipson & Smyth (2010), section 4,
doi:10.2202/1544-6115.1585 (continuous scores). For the conservative
bound with ties see Romano et al. (2019), arXiv:1905.03222, Appendix A,
Lemma 2. A score equal to the cutoff does not reject.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L41-L80)

## particula.experimental_design.equilibrium_ccn_response

*function*

```python
def equilibrium_ccn_response(name, config, *, box=0, saturation_index=0)
```

Re-exported from: `particula.experimental_design.prediction`

Sample equilibrium activated number density [m^-3] at one setting.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L77-L89)

## particula.experimental_design.evaluate_designs

*function*

```python
def evaluate_designs(designs, simulate_scores, *, campaigns, seed, alpha=0.05)
```

Re-exported from: `particula.experimental_design.power`

Run the complete analysis with independent calibration and test streams.

designs maps design names to user settings (e.g. channels, run count and
precision). simulate_scores(settings, truth, campaigns, rng) must simulate
and fit entire independent campaigns, returning one score per campaign.
truth is either 'null' or 'alternative'. Results retain design order.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L94-L134)

## particula.experimental_design.extinction_response

*function*

```python
def extinction_response(name, config, *, box=0, wavelength_index=0)
```

Re-exported from: `particula.experimental_design.prediction`

Sample population extinction [m^-1] through the live optical observer.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L92-L112)

## particula.experimental_design.fit_observations

*function*

```python
def fit_observations(observed: Signals, candidates: Mapping[str, Callable], *, covariance, starts, bounds=(-np.inf, np.inf), heldout=None, max_nfev=500)
```

Re-exported from: `particula.experimental_design.inference`

Refit each candidate with shared nuisance bounds, starts and budget.

Each candidate maps a parameter vector to Signals. Use starts=[[]] for
fixed predictions. Covariance follows observed.names and is shared across
models. Supply a channel matrix, a matrix per time, or a full joint matrix
in row-major time/channel order. Missing readings (NaN) drop out. A
detection limit is informative censoring; use a censored likelihood or
calibrate the entire missing-value rule in independent simulated campaigns.
heldout marks observations scored conditionally on the training residuals
with the same fixed covariance, without fitting to their values.

For p fitted parameters, the covariance check scales each training
Jacobian column by max(1, abs(parameter)), following the nominal
two-point difference steps. Each row is scaled by the largest of
the reading's marginal standard deviation, absolute observation plus
a bound on the residual, largest absolute local parameter contribution,
and a rounding scale for reversing the whitening.
Column peaks are capped at one. Pivoted QR on the transpose selects
p rows for the numerical rank test.

The minimum singular value must exceed 32 * sqrt(p * float64 epsilon)
times the larger of one and the maximum singular value. Weak but
identifiable directions can fall below this cutoff. Parameter units,
curvature, backgrounds and model noise can affect the result. With
small assumed errors, numerical slopes at a stationary point can
make a redundant model appear resolved.
The whitened triangular factor must also retain full numerical rank
after column normalization.
The fit and covariance calculation retain the full measurement covariance.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L278-L333)

## particula.experimental_design.monte_carlo_pvalue

*function*

```python
def monte_carlo_pvalue(calibration_scores, observed_score)
```

Re-exported from: `particula.experimental_design.power`

Return the upper-tail rank p-value, counting ties and the observation.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L83-L91)

## particula.experimental_design.predict

*function*

```python
def predict(state, process, schedule, responses, *, time_step, device='numpy', seed=0)
```

Re-exported from: `particula.experimental_design.prediction`

Advance a detached realization and predict exposure-mean signals.

Use simulation-relative seconds for schedule (point times or start/end
pairs). All endpoints must lie on the fixed timestep. Finite exposures
use the composite trapezoidal rule over every enclosed step. Refine the
timestep to check convergence. An instrument with a nonlinear response
is evaluated before time averaging. Simulation physics and supported
particle representations are those of the selected runnable and backend.
Use 'numpy' for native CPU, 'cpu' for Warp CPU or 'cuda:0' for CUDA.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/prediction.py#L170-L224)

## particula.experimental_design.qualifying_designs

*function*

```python
def qualifying_designs(results, *, target_power, maximum_false_positive_rate, use_intervals=True)
```

Re-exported from: `particula.experimental_design.power`

Select designs meeting both operating targets on fresh validation.

By default compare the lower 95% Wilson power limit and upper 95% false
positive limit to the targets. These are separate pointwise intervals.
Validate the chosen design again if it was selected across a broad sweep.
Set use_intervals=False to select by point estimates.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L137-L166)

## particula.experimental_design.rank_candidates

*function*

```python
def rank_candidates(losses, *, minimum_gap)
```

Re-exported from: `particula.experimental_design.inference`

Return the best candidate or None when its runner-up is too close.

Use comparable losses evaluated on the same data. Calibrate minimum_gap
with the entire fitting/search procedure, including the unresolved call.
Exact ties always remain unresolved.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/inference.py#L336-L358)

## particula.experimental_design.score_template_bank

*function*

```python
def score_template_bank(training, held_out, templates, *, scale, device='numpy', batch_size=256)
```

Re-exported from: `particula.experimental_design.template_bank`

Select a nuisance setting on training data and score a fresh replicate.

training and held_out have axes (campaign, exposure, channel). templates
has axes (candidate, nuisance setting, exposure, channel); each entry is
an expected signal in physical units. scale gives one positive standard
deviation per channel. This loss assumes independent Gaussian errors
after conditioning on the nuisance setting and complete measurements.
Use a covariance-aware likelihood for correlated or masked measurements.
Each candidate independently selects its minimum training loss. Exact
ties select the first supplied setting. Return held-out half squared
standardized residual sums with axes (campaign, candidate).

Device 'numpy' supplies the reference. 'cpu' or 'cuda:0' selects native
Warp. The Warp implementation uploads the template bank once and batches
independent campaign pairs, downloading only the held-out losses.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/template_bank.py#L8-L76)

## particula.experimental_design.signal_contrast

*function*

```python
def signal_contrast(observations, weights, covariance, *, confidence=0.95)
```

Re-exported from: `particula.experimental_design.signals`

Estimate a prespecified linear effect across readings in like units.

For dimensionless weights w, the effect is w.T y and its variance is
w.T covariance w. Weights have the same shape as observations.values.
Supply full time-by-channel covariance in flattened row-major order.
Use the measurement (or estimator) covariance appropriate to these values.
The normal interval assumes a known covariance and Gaussian contrast.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L171-L219)

## particula.experimental_design.simulate_experiment

*function*

```python
def simulate_experiment(state, process, schedule, responses, instrument, *, time_step, seed, campaign_id=0, run_id=0, realize=None, device='numpy')
```

Re-exported from: `particula.experimental_design.uncertainty`

Simulate a single independent run within a reproducible campaign.

realize(detached_state, detached_process, rng) returns a state/process pair,
for example after drawing initial size and a kinetic coefficient. Each run
has separate streams for these inputs, process dynamics, and instrument
noise. Repeating (seed, campaign_id, run_id) replays it in any batch order.

On NumPy, a fresh run starts statistical particle draws at counter zero
on a detached copy of the realized state. Direct NumPy predict calls
retain the supplied particle streams. Use CPUSimulation.resume for exact
continuation of a checkpoint.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/uncertainty.py#L183-L246)

**Modules**

- `particula.experimental_design._template_warp`
- `particula.experimental_design.inference`
- `particula.experimental_design.power`
- `particula.experimental_design.prediction`
- `particula.experimental_design.signals`
- `particula.experimental_design.template_bank`
- `particula.experimental_design.uncertainty`
