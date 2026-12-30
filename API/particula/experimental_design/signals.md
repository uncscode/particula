# particula.experimental_design.signals

*module*

Named scalar channels, exposure intervals, and measured signals.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L1-L1)

## particula.experimental_design.signals.SignalContrast

*class* · *dataclass*

```python
class SignalContrast
```

Linear physical effect and normal interval for known covariance.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L161-L168)

### particula.experimental_design.signals.SignalContrast.estimate

*attribute* · *instance attribute*

```python
estimate: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L165-L165)

### particula.experimental_design.signals.SignalContrast.interval

*attribute* · *instance attribute*

```python
interval: tuple[float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L167-L167)

### particula.experimental_design.signals.SignalContrast.standard_error

*attribute* · *instance attribute*

```python
standard_error: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L166-L166)

### particula.experimental_design.signals.SignalContrast.unit

*attribute* · *instance attribute*

```python
unit: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L168-L168)

### particula.experimental_design.signals.SignalContrast.__init__

*method*

```python
def __init__(estimate: float, standard_error: float, interval: tuple[float, float], unit: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L0-L0)

## particula.experimental_design.signals.Signals

*class* · *dataclass*

```python
class Signals
```

Expected or measured time-by-channel values in declared physical units.

A one-dimensional schedule denotes instantaneous readings. Missing observed
values use NaN. Censoring flags from simulated readings are retained in
the corresponding simulated experiment result.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L46-L133)

### particula.experimental_design.signals.Signals.names

*attribute* · *instance attribute*

```python
names: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L56-L56)

### particula.experimental_design.signals.Signals.schedule

*attribute* · *instance attribute*

```python
schedule: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L55-L55)

### particula.experimental_design.signals.Signals.units

*attribute* · *instance attribute*

```python
units: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L57-L57)

### particula.experimental_design.signals.Signals.values

*attribute* · *instance attribute*

```python
values: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L58-L58)

### particula.experimental_design.signals.Signals.__init__

*method*

```python
def __init__(schedule: np.ndarray, names: tuple[str, ...], units: tuple[str, ...], values: np.ndarray) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L0-L0)

### particula.experimental_design.signals.Signals.__post_init__

*method*

```python
def __post_init__()
```

Copy inputs and validate the time and channel coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L60-L80)

### particula.experimental_design.signals.Signals.aligned

*method*

```python
def aligned(reference)
```

Return values in reference order with matching units and times.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L82-L91)

### particula.experimental_design.signals.Signals.chamber_inputs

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

### particula.experimental_design.signals.Signals.from_measurement

*method* · *classmethod*

```python
def from_measurement(measurement, *, schedule, columns)
```

Import scalar scan columns already selected in the experiment frame.

schedule supplies model-relative seconds for each recorded scan in
source row order. Use the imported profile's output units and apply
its quality policy and time alignment before selecting these rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L119-L133)

### particula.experimental_design.signals.Signals.likelihood

*method*

```python
def likelihood(covariance)
```

Build a masked Gaussian likelihood in this object's channel order.

Supply one channel covariance matrix or one per reading. Cross-time
systematic errors require explicit nuisance parameters or a joint
covariance (see fit_observations).

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L93-L102)

## particula.experimental_design.signals._labels

*function*

```python
def _labels(values, label)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L11-L17)

## particula.experimental_design.signals._readonly

*function*

```python
def _readonly(values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L20-L23)

## particula.experimental_design.signals.covariance_factor

*function*

```python
def covariance_factor(cov, width)
```

Factor a positive semidefinite channel covariance in mixed units.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L136-L158)

## particula.experimental_design.signals.intervals

*function*

```python
def intervals(schedule)
```

Return validated (start, end) pairs in seconds, ordered by end time.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L26-L43)

## particula.experimental_design.signals.signal_contrast

*function*

```python
def signal_contrast(observations, weights, covariance, *, confidence=0.95)
```

Estimate a prespecified linear effect across readings in like units.

For dimensionless weights w, the effect is w.T y and its variance is
w.T covariance w. Weights have the same shape as observations.values.
Supply full time-by-channel covariance in flattened row-major order.
Use the measurement (or estimator) covariance appropriate to these values.
The normal interval assumes a known covariance and Gaussian contrast.

[View source](https://github.com/uncscode/particula/blob/main/particula/experimental_design/signals.py#L171-L219)
