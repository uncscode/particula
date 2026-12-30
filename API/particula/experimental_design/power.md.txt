# particula.experimental_design.power

*module*

Finite-simulation calibration and power of process-discrimination tests.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L1-L1)

## particula.experimental_design.power.PowerResult

*class* · *dataclass*

```python
class PowerResult
```

Rows are null/alternative truth, columns retain/reject the null.

Wilson intervals describe fresh Monte Carlo trials conditional on the
realized calibration threshold and the assumed data-generating models.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L25-L38)

### particula.experimental_design.power.PowerResult.false_positive_interval

*attribute* · *instance attribute*

```python
false_positive_interval: tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L37-L37)

### particula.experimental_design.power.PowerResult.false_positive_rate

*attribute* · *instance attribute*

```python
false_positive_rate: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L35-L35)

### particula.experimental_design.power.PowerResult.power

*attribute* · *instance attribute*

```python
power: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L36-L36)

### particula.experimental_design.power.PowerResult.power_interval

*attribute* · *instance attribute*

```python
power_interval: tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L38-L38)

### particula.experimental_design.power.PowerResult.table

*attribute* · *instance attribute*

```python
table: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L34-L34)

### particula.experimental_design.power.PowerResult.threshold

*attribute* · *instance attribute*

```python
threshold: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L33-L33)

### particula.experimental_design.power.PowerResult.__init__

*method*

```python
def __init__(threshold: float, table: np.ndarray, false_positive_rate: float, power: float, false_positive_interval: tuple[float, float], power_interval: tuple[float, float]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L0-L0)

## particula.experimental_design.power._interval

*function*

```python
def _interval(calls)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L18-L22)

## particula.experimental_design.power._scores

*function*

```python
def _scores(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L11-L15)

## particula.experimental_design.power.calibrate_test

*function*

```python
def calibrate_test(calibration_scores, null_scores, alternative_scores, *, alpha=0.05)
```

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

## particula.experimental_design.power.evaluate_designs

*function*

```python
def evaluate_designs(designs, simulate_scores, *, campaigns, seed, alpha=0.05)
```

Run the complete analysis with independent calibration and test streams.

designs maps design names to user settings (e.g. channels, run count and
precision). simulate_scores(settings, truth, campaigns, rng) must simulate
and fit entire independent campaigns, returning one score per campaign.
truth is either 'null' or 'alternative'. Results retain design order.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L94-L134)

## particula.experimental_design.power.monte_carlo_pvalue

*function*

```python
def monte_carlo_pvalue(calibration_scores, observed_score)
```

Return the upper-tail rank p-value, counting ties and the observation.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L83-L91)

## particula.experimental_design.power.qualifying_designs

*function*

```python
def qualifying_designs(results, *, target_power, maximum_false_positive_rate, use_intervals=True)
```

Select designs meeting both operating targets on fresh validation.

By default compare the lower 95% Wilson power limit and upper 95% false
positive limit to the targets. These are separate pointwise intervals.
Validate the chosen design again if it was selected across a broad sweep.
Set use_intervals=False to select by point estimates.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/power.py#L137-L166)
