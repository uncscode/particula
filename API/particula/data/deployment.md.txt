# particula.data.deployment

*module*

Deployment and calibration records for time-resolved instrument products.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L1-L1)

## particula.data.deployment.Calibration

*class* · *dataclass*

```python
class Calibration
```

Traceable coefficients valid over a half-open UTC interval.

**Parameters**

- `reference` (`str`) — Unique certificate or revision identifier.
- `operation` (`str`) — Qualified operation consuming these coefficients.
- `start` (`datetime | str`) — Inclusive effective time with explicit timezone.
- `stop` (`datetime | str`) — Exclusive effective time.
- `coefficients` (`dict[str, float]`) — Finite numbers keyed by the operation's coefficient names.
- `units` (`dict[str, str]`) — Unit of each coefficient.
- `source` (`str`) — Traceable source of the calibration.
- `group` (`str | None`) (default: `None`) — Optional shared name for consecutive revisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L24-L68)

### particula.data.deployment.Calibration.coefficients

*attribute* · *instance attribute*

```python
coefficients: dict[str, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L43-L43)

### particula.data.deployment.Calibration.group

*attribute* · *class attribute* · *instance attribute*

```python
group: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L46-L46)

### particula.data.deployment.Calibration.operation

*attribute* · *instance attribute*

```python
operation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L40-L40)

### particula.data.deployment.Calibration.reference

*attribute* · *instance attribute*

```python
reference: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L39-L39)

### particula.data.deployment.Calibration.source

*attribute* · *instance attribute*

```python
source: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L45-L45)

### particula.data.deployment.Calibration.start

*attribute* · *instance attribute*

```python
start: datetime | str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L41-L41)

### particula.data.deployment.Calibration.stop

*attribute* · *instance attribute*

```python
stop: datetime | str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L42-L42)

### particula.data.deployment.Calibration.units

*attribute* · *instance attribute*

```python
units: dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L44-L44)

### particula.data.deployment.Calibration.__init__

*method*

```python
def __init__(reference: str, operation: str, start: datetime | str, stop: datetime | str, coefficients: dict[str, float], units: dict[str, str], source: str, group: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L0-L0)

### particula.data.deployment.Calibration.record

*method*

```python
def record() -> dict
```

Validate the certificate and return JSON-compatible UTC metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L48-L68)

## particula.data.deployment.Deployment

*class* · *dataclass*

```python
class Deployment
```

Identify an instrument instance, its inlet and sample-volume basis.

**Parameters**

- `name` (`str`) — Run-specific deployment name.
- `inlet` (`str | None`) (default: `None`) — Sampling location or flow path.
- `volume_basis` (`str | None`) (default: `None`) — Reference conditions for sample volume, such as ambient.
- `serial` (`str | None`) (default: `None`) — Instrument serial number, when known.
- `calibrations` (`tuple[Calibration, ...]`) (default: `()`) — Effective-dated records available to this deployment.
- `start` (`datetime | str | None`) (default: `None`) — Optional inclusive start of deployment.
- `stop` (`datetime | str | None`) (default: `None`) — Optional exclusive end of deployment.
- `site` (`str | None`) (default: `None`) — Optional site identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L71-L113)

### particula.data.deployment.Deployment.calibrations

*attribute* · *class attribute* · *instance attribute*

```python
calibrations: tuple[Calibration, ...] = ()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L90-L90)

### particula.data.deployment.Deployment.inlet

*attribute* · *class attribute* · *instance attribute*

```python
inlet: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L87-L87)

### particula.data.deployment.Deployment.name

*attribute* · *instance attribute*

```python
name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L86-L86)

### particula.data.deployment.Deployment.serial

*attribute* · *class attribute* · *instance attribute*

```python
serial: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L89-L89)

### particula.data.deployment.Deployment.site

*attribute* · *class attribute* · *instance attribute*

```python
site: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L93-L93)

### particula.data.deployment.Deployment.start

*attribute* · *class attribute* · *instance attribute*

```python
start: datetime | str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L91-L91)

### particula.data.deployment.Deployment.stop

*attribute* · *class attribute* · *instance attribute*

```python
stop: datetime | str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L92-L92)

### particula.data.deployment.Deployment.volume_basis

*attribute* · *class attribute* · *instance attribute*

```python
volume_basis: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L88-L88)

### particula.data.deployment.Deployment.__init__

*method*

```python
def __init__(name: str, inlet: str | None = None, volume_basis: str | None = None, serial: str | None = None, calibrations: tuple[Calibration, ...] = (), start: datetime | str | None = None, stop: datetime | str | None = None, site: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L0-L0)

### particula.data.deployment.Deployment.record

*method*

```python
def record() -> dict
```

Normalize times and verify unique calibration references.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L95-L113)

## particula.data.deployment.utc_time

*function*

```python
def utc_time(value: datetime | str) -> datetime
```

Normalize an offset-aware bound exactly representable in microseconds.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/deployment.py#L9-L21)
