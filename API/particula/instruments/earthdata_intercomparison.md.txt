# particula.instruments.earthdata_intercomparison

*module*

ATom observed and collocated model particle number on their native bins.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L1-L1)

## particula.instruments.earthdata_intercomparison.FlightNumberDistribution

*class* · *dataclass*

```python
class FlightNumberDistribution
```

Dry diameter bins and number per bin per m³ at 0 °C and 1013 hPa.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L12-L24)

### particula.instruments.earthdata_intercomparison.FlightNumberDistribution.diameter_m

*attribute* · *instance attribute*

```python
diameter_m: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L21-L21)

### particula.instruments.earthdata_intercomparison.FlightNumberDistribution.edges_m

*attribute* · *instance attribute*

```python
edges_m: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L22-L22)

### particula.instruments.earthdata_intercomparison.FlightNumberDistribution.latitude

*attribute* · *instance attribute*

```python
latitude: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L18-L18)

### particula.instruments.earthdata_intercomparison.FlightNumberDistribution.longitude

*attribute* · *instance attribute*

```python
longitude: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L19-L19)

### particula.instruments.earthdata_intercomparison.FlightNumberDistribution.number_per_bin_m3

*attribute* · *instance attribute*

```python
number_per_bin_m3: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L23-L23)

### particula.instruments.earthdata_intercomparison.FlightNumberDistribution.origin

*attribute* · *instance attribute*

```python
origin: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L16-L16)

### particula.instruments.earthdata_intercomparison.FlightNumberDistribution.pressure_pa

*attribute* · *instance attribute*

```python
pressure_pa: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L20-L20)

### particula.instruments.earthdata_intercomparison.FlightNumberDistribution.sources

*attribute* · *instance attribute*

```python
sources: tuple[Path, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L24-L24)

### particula.instruments.earthdata_intercomparison.FlightNumberDistribution.time_utc

*attribute* · *instance attribute*

```python
time_utc: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L17-L17)

### particula.instruments.earthdata_intercomparison.FlightNumberDistribution.__init__

*method*

```python
def __init__(origin: str, time_utc: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, pressure_pa: np.ndarray, diameter_m: np.ndarray, edges_m: np.ndarray, number_per_bin_m3: np.ndarray, sources: tuple[Path, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L0-L0)

## particula.instruments.earthdata_intercomparison._check_model_bins

*function*

```python
def _check_model_bins(names, grid, data)
```

Check the 40 ordered APM channels, including known repeated labels.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L46-L73)

## particula.instruments.earthdata_intercomparison._check_window

*function*

```python
def _check_window(rows: slice) -> None
```

Require nonnegative scan indices and contiguous, forward sampling.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L76-L84)

## particula.instruments.earthdata_intercomparison._rows

*function*

```python
def _rows(path, window, *, tabular)
```

Read the column header and a contiguous window of flight data rows.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L27-L43)

## particula.instruments.earthdata_intercomparison.read_atom_intercomparison

*function*

```python
def read_atom_intercomparison(path: str | Path, *, diameters: str | Path, rows: slice, flight_parameters: str | Path | None = None) -> FlightNumberDistribution
```

Read observed or collocated CAM5/GEOS APM spectra on native dry bins.

**Parameters**

- `path` (`str | Path`) — Original ATom-1 or ATom-2 observation table or daily model file.
- `diameters` (`str | Path`) — ATom diameter table for observations, or the APM diameter table for model output.
- `rows` (`slice`) — Nonnegative contiguous scan indices, with an exclusive stop.
- `flight_parameters` (`str | Path | None`) (default: `None`) — Matching deployment's SDparams file for observations. Omit for model output.

**Returns**

- (`FlightNumberDistribution`) — Scan-by-bin number concentrations in m⁻³ at 0 °C and 1013 hPa,
- (`FlightNumberDistribution`) — dry diameter centers and edges in metres, UTC, pressure in Pa and
- (`FlightNumberDistribution`) — position in the archive's latitude/longitude convention. Observed
- (`FlightNumberDistribution`) — dN/dlog10(D) is integrated using the published bin widths.

**Raises**

- `ValueError` — The file, companion grid, scan selection or deployment
cannot be matched to the expected layout.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_intercomparison.py#L87-L191)
