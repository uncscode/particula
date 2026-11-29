# particula.instruments._icartt

*module*

Shared ICARTT 1001 decoding for NASA aerosol flight measurements.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L1-L1)

## particula.instruments._icartt.FlightTable

*class* · *dataclass*

```python
class FlightTable
```

Unpacked measurements, QC codes, UTC scans and source metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L18-L43)

### particula.instruments._icartt.FlightTable.comments

*attribute* · *instance attribute*

```python
comments: dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L24-L24)

### particula.instruments._icartt.FlightTable.descriptions

*attribute* · *instance attribute*

```python
descriptions: list[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L23-L23)

### particula.instruments._icartt.FlightTable.flags

*attribute* · *instance attribute*

```python
flags: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L26-L26)

### particula.instruments._icartt.FlightTable.manifest

*attribute* · *instance attribute*

```python
manifest: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L28-L28)

### particula.instruments._icartt.FlightTable.names

*attribute* · *instance attribute*

```python
names: list[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L22-L22)

### particula.instruments._icartt.FlightTable.scans

*attribute* · *instance attribute*

```python
scans: pl.DataFrame
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L27-L27)

### particula.instruments._icartt.FlightTable.values

*attribute* · *instance attribute*

```python
values: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L25-L25)

### particula.instruments._icartt.FlightTable.__init__

*method*

```python
def __init__(names: list[str], descriptions: list[str], comments: dict[str, str], values: np.ndarray, flags: np.ndarray, scans: pl.DataFrame, manifest: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L0-L0)

### particula.instruments._icartt.FlightTable.product

*method*

```python
def product(profile, grids, columns, **metadata) -> Measurement
```

Bind science fields to source scans and their provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L30-L43)

## particula.instruments._icartt._header

*function*

```python
def _header(stream)
```

Parse the ICARTT header and check channel order and scale factors.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L46-L88)

## particula.instruments._icartt.read_flight_table

*function*

```python
def read_flight_table(path: str | Path) -> FlightTable
```

Decode ICARTT 1001 channels and apply scale factors after flagging.

**Parameters**

- `path` (`str | Path`) — Local flight file with elapsed seconds on its UTC clock.

**Returns**

- (`FlightTable`) — A flight table with one row per scan and one column per dependent
- (`FlightTable`) — channel. Flagged values are NaN. Codes distinguish missing (1),
- (`FlightTable`) — below detection (2) and above detection (3) from valid data (0).

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/_icartt.py#L91-L182)
