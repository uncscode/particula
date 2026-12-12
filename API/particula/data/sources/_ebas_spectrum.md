# particula.data.sources._ebas_spectrum

*module*

Decode the EBAS Level 2 mobility-size spectrum for one sampling interval.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L1-L1)

## particula.data.sources._ebas_spectrum._MEAN

*attribute* · *module attribute*

```python
_MEAN = 'v_particle_number_size_distribution_amean'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L11-L11)

## particula.data.sources._ebas_spectrum.EbasSpectrum

*class* · *dataclass*

```python
class EbasSpectrum
```

One hourly mobility spectrum with its original sampling conditions.

**Attributes**

- `start` (`datetime`) — Inclusive UTC beginning of the source observation.
- `end` (`datetime`) — Exclusive UTC end of the observation.
- `diameter_nm` (`NDArray[np.float64]`) — Mobility-diameter centers in nm, in source channel order.
- `diameter_bounds_nm` (`NDArray[np.float64] | None`) — Reported lower and upper bin edges in nm, shape (bins, 2), or None when the provider supplies only centers.
- `dndlog10` (`NDArray[np.float64]`) — Arithmetic-mean dN/dlog10(D) per cubic centimeter, one value per diameter. Missing values are NaN. Finite flagged values retain their original concentrations.
- `units` (`str`) — Native concentration unit from the distribution variable.
- `flags` (`NDArray[np.integer]`) — Original integer EBAS codes, shape (bins, flag slots). Zero denotes an unused slot for this product.
- `bin_metadata` (`tuple[dict, ...]`) — Per-channel metadata for the selected metadata epoch, including inlet and dryer information where supplied.
- `doi` (`str`) — Persistent identifier of the original file.
- `citation` (`str`) — Dataset attribution supplied by EBAS.
- `license` (`str`) — License supplied by EBAS.
- `station` (`str`) — EBAS station code.
- `instrument` (`str`) — EBAS instrument name.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L52-L102)

### particula.data.sources._ebas_spectrum.EbasSpectrum.bin_metadata

*attribute* · *instance attribute*

```python
bin_metadata: tuple[dict, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L84-L84)

### particula.data.sources._ebas_spectrum.EbasSpectrum.citation

*attribute* · *instance attribute*

```python
citation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L86-L86)

### particula.data.sources._ebas_spectrum.EbasSpectrum.diameter_bounds_nm

*attribute* · *instance attribute*

```python
diameter_bounds_nm: NDArray[np.float64] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L80-L80)

### particula.data.sources._ebas_spectrum.EbasSpectrum.diameter_nm

*attribute* · *instance attribute*

```python
diameter_nm: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L79-L79)

### particula.data.sources._ebas_spectrum.EbasSpectrum.dndlog10

*attribute* · *instance attribute*

```python
dndlog10: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L81-L81)

### particula.data.sources._ebas_spectrum.EbasSpectrum.doi

*attribute* · *instance attribute*

```python
doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L85-L85)

### particula.data.sources._ebas_spectrum.EbasSpectrum.end

*attribute* · *instance attribute*

```python
end: datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L78-L78)

### particula.data.sources._ebas_spectrum.EbasSpectrum.flags

*attribute* · *instance attribute*

```python
flags: NDArray[np.integer]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L83-L83)

### particula.data.sources._ebas_spectrum.EbasSpectrum.instrument

*attribute* · *instance attribute*

```python
instrument: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L89-L89)

### particula.data.sources._ebas_spectrum.EbasSpectrum.license

*attribute* · *instance attribute*

```python
license: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L87-L87)

### particula.data.sources._ebas_spectrum.EbasSpectrum.start

*attribute* · *instance attribute*

```python
start: datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L77-L77)

### particula.data.sources._ebas_spectrum.EbasSpectrum.station

*attribute* · *instance attribute*

```python
station: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L88-L88)

### particula.data.sources._ebas_spectrum.EbasSpectrum.units

*attribute* · *instance attribute*

```python
units: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L82-L82)

### particula.data.sources._ebas_spectrum.EbasSpectrum.__init__

*method*

```python
def __init__(start: datetime, end: datetime, diameter_nm: NDArray[np.float64], diameter_bounds_nm: NDArray[np.float64] | None, dndlog10: NDArray[np.float64], units: str, flags: NDArray[np.integer], bin_metadata: tuple[dict, ...], doi: str, citation: str, license: str, station: str, instrument: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L0-L0)

### particula.data.sources._ebas_spectrum.EbasSpectrum.integrated_number

*method*

```python
def integrated_number() -> float
```

Sum dN/dlog10(D) times each reported log10 width, in cm⁻³.

**Raises**

- `ValueError` — Bounds are unavailable or a bin is flagged or missing.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L91-L102)

## particula.data.sources._ebas_spectrum._grid

*function*

```python
def _grid(ds, epoch: int)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L128-L171)

## particula.data.sources._ebas_spectrum._identity

*function*

```python
def _identity(ds) -> dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L31-L49)

## particula.data.sources._ebas_spectrum._interval

*function*

```python
def _interval(ds, name: str, instant: datetime)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L105-L125)

## particula.data.sources._ebas_spectrum._reader

*function*

```python
def _reader()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L21-L28)

## particula.data.sources._ebas_spectrum._utc

*function*

```python
def _utc(value: str | datetime) -> datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L14-L18)

## particula.data.sources._ebas_spectrum.read_ebas_spectrum

*function*

```python
def read_ebas_spectrum(path: str | Path, at: str | datetime) -> EbasSpectrum
```

Read one Level 2 Birkenes DMPS spectrum at a timezone-aware instant.

**Parameters**

- `path` (`str | Path`) — Local original EBAS NetCDF file, including its native QC data.
- `at` (`str | datetime`) — UTC or offset-aware instant within the observation's half-open time bounds. Each file retains its own diameter grid.

**Returns**

- (`EbasSpectrum`) — Arithmetic-mean spectrum, original flags and interval-specific metadata.

**Raises**

- `ValueError` — Missing or ambiguous interval, unsupported data layout,
invalid grid, or inconsistent metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L174-L231)
