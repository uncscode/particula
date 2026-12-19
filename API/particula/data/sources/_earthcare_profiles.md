# particula.data.sources._earthcare_profiles

*module*

Read collocated EarthCARE A-EBD and A-TC profiles on native grids.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L1-L1)

## particula.data.sources._earthcare_profiles._SUFFIX

*attribute* · *module attribute*

```python
_SUFFIX = {'high': '', 'medium': '_medium_resolution', 'low': '_low_resolution'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L15-L15)

## particula.data.sources._earthcare_profiles.EarthcareProfiles

*class* · *dataclass*

```python
class EarthcareProfiles
```

Selected ATLID profiles in original along-track and vertical order.

**Attributes**

- `pair` (`EarthcarePair`) — Original product IDs, processing baseline, coverage and region.
- `resolution` (`str`) — Matched high, medium or low horizontal retrieval.
- `indices` (`NDArray[np.intp]`) — Zero-based source profile indices inside the requested box.
- `time` (`NDArray[np.float64]`) — Native profile timestamps, one per selected profile.
- `time_units` (`str`) — Source time unit and epoch, as written by ESA.
- `latitude` (`NDArray[np.float64]`) — Profile latitude in degrees north.
- `longitude` (`NDArray[np.float64]`) — Profile longitude in degrees east.
- `height` (`NDArray[np.float64]`) — Native heights in metres, shaped (profiles, levels).
- `extinction` (`NDArray[np.float64]`) — Particle extinction at 355 nm in inverse metres, shaped like height. Negative target codes, missing values and joint Mie and Rayleigh attenuation yield NaN.
- `classification` (`NDArray[np.float64]`) — Target codes on the same grid, including -3 (missing), -2 (surface), -1 (noise in both channels) and 0 (clear). Fill values are NaN.
- `extinction_flags` (`dict[str, NDArray]`) — Original A-EBD quality and status fields by name.
- `classification_flags` (`dict[str, NDArray]`) — Original A-TC quality and status fields by name. Both flag mappings retain the native axes after profile selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L18-L53)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.classification

*attribute* · *instance attribute*

```python
classification: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L51-L51)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.classification_flags

*attribute* · *instance attribute*

```python
classification_flags: dict[str, NDArray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L53-L53)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.extinction

*attribute* · *instance attribute*

```python
extinction: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L50-L50)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.extinction_flags

*attribute* · *instance attribute*

```python
extinction_flags: dict[str, NDArray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L52-L52)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.height

*attribute* · *instance attribute*

```python
height: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L49-L49)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.indices

*attribute* · *instance attribute*

```python
indices: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L44-L44)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.latitude

*attribute* · *instance attribute*

```python
latitude: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L47-L47)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.longitude

*attribute* · *instance attribute*

```python
longitude: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L48-L48)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.pair

*attribute* · *instance attribute*

```python
pair: EarthcarePair
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L42-L42)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.resolution

*attribute* · *instance attribute*

```python
resolution: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L43-L43)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.time

*attribute* · *instance attribute*

```python
time: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L45-L45)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.time_units

*attribute* · *instance attribute*

```python
time_units: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L46-L46)

### particula.data.sources._earthcare_profiles.EarthcareProfiles.__init__

*method*

```python
def __init__(pair: EarthcarePair, resolution: str, indices: NDArray[np.intp], time: NDArray[np.float64], time_units: str, latitude: NDArray[np.float64], longitude: NDArray[np.float64], height: NDArray[np.float64], extinction: NDArray[np.float64], classification: NDArray[np.float64], extinction_flags: dict[str, NDArray], classification_flags: dict[str, NDArray]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L0-L0)

## particula.data.sources._earthcare_profiles._attenuated

*function*

```python
def _attenuated(flags, shape)
```

Joint channel attenuation can coexist with a nonnegative A-TC code.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L82-L88)

## particula.data.sources._earthcare_profiles._flags

*function*

```python
def _flags(group, mask)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L73-L79)

## particula.data.sources._earthcare_profiles._profiles

*function*

```python
def _profiles(pair, ebd, tc, resolution)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L91-L162)

## particula.data.sources._earthcare_profiles._units

*function*

```python
def _units(field) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L68-L70)

## particula.data.sources._earthcare_profiles._values

*function*

```python
def _values(field) -> NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L56-L65)

## particula.data.sources._earthcare_profiles.read_earthcare_profiles

*function*

```python
def read_earthcare_profiles(pair: EarthcarePair, directory: str | Path, *, resolution: str = 'high', filenames: tuple[str, str] | None = None) -> EarthcareProfiles
```

Check alignment across both full frames before selecting profiles.

**Parameters**

- `pair` (`EarthcarePair`) — Matched A-EBD and A-TC assets with geographic search bounds.
- `directory` (`str | Path`) — Directory containing both original HDF5 files. Each fixed header must identify the selected ESA product.
- `resolution` (`str`) (default: `'high'`) — Use the same high, medium or low product in both files.
- `filenames` (`tuple[str, str] | None`) (default: `None`) — Local A-EBD and A-TC basenames, in that order, for files from another archive such as JAXA G-Portal. Explicit names also require matching catalog sizes when available. Defaults to ESA names.

**Returns**

- (`EarthcareProfiles`) — Paired profiles whose centers fall within the closed box. The first
- (`EarthcareProfiles`) — dimension is zero when the catalog footprint contains no such center.
- (`EarthcareProfiles`) — Quality flags are retained for analysis-specific screening.

**Raises**

- `ValueError` — Missing reader, unsupported resolution, absent science
fields, invalid basenames, inconsistent product identity or size,
or mismatched coordinates, units or grids.
- `OSError` — A file is missing or unreadable.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L165-L227)
