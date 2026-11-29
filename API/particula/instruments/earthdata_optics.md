# particula.instruments.earthdata_optics

*module*

Read native-grid aerosol diagnostics from local MAIAC or MERRA-2 files.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L1-L1)

## particula.instruments.earthdata_optics._FULL_AXIS

*attribute* · *module attribute*

```python
_FULL_AXIS = slice(None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L11-L11)

## particula.instruments.earthdata_optics._MERRA_DIAGNOSTICS

*attribute* · *module attribute*

```python
_MERRA_DIAGNOSTICS = {'TOTEXTTAU': '1', : {species + measure: units for species in ('BC', 'OC', 'DU', 'SS', 'SO4') for (measure, units) in (('SMASS', 'kg m-3'), ('CMASS', 'kg m-2'))}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L193-L200)

## particula.instruments.earthdata_optics.ColumnOpticalDepth

*class* · *dataclass*

```python
class ColumnOpticalDepth
```

One native-grid window of dimensionless total column optical depth.

Values have shape (y, x) with NaN for excluded cells. For MAIAC, y and
x are tile row and column indices and grid_metadata holds the original
HDF-EOS grid definition. MERRA-2 supplies latitude and longitude centers
in degrees. time_utc is the archive timestamp for the identified overpass
or averaging period. The source path links to the download receipt.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L14-L37)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.axes

*attribute* · *instance attribute*

```python
axes: tuple[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L28-L28)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.grid_metadata

*attribute* · *instance attribute*

```python
grid_metadata: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L37-L37)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.quality_flags

*attribute* · *instance attribute*

```python
quality_flags: np.ndarray | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L36-L36)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.short_name

*attribute* · *instance attribute*

```python
short_name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L32-L32)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.source

*attribute* · *instance attribute*

```python
source: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L31-L31)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.time_support

*attribute* · *instance attribute*

```python
time_support: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L30-L30)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.time_utc

*attribute* · *instance attribute*

```python
time_utc: datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L29-L29)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.values

*attribute* · *instance attribute*

```python
values: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L25-L25)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.variable

*attribute* · *instance attribute*

```python
variable: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L34-L34)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.version

*attribute* · *instance attribute*

```python
version: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L33-L33)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.wavelength_nm

*attribute* · *instance attribute*

```python
wavelength_nm: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L35-L35)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.x

*attribute* · *instance attribute*

```python
x: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L27-L27)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.y

*attribute* · *instance attribute*

```python
y: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L26-L26)

### particula.instruments.earthdata_optics.ColumnOpticalDepth.__init__

*method*

```python
def __init__(values: np.ndarray, y: np.ndarray, x: np.ndarray, axes: tuple[str, str], time_utc: datetime, time_support: str, source: Path, short_name: str, version: str, variable: str, wavelength_nm: float, quality_flags: np.ndarray | None, grid_metadata: str | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L0-L0)

## particula.instruments.earthdata_optics.Merra2AerosolField

*class* · *dataclass*

```python
class Merra2AerosolField
```

One 2-D grid window in native SI units at a model time and level.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L142-L157)

### particula.instruments.earthdata_optics.Merra2AerosolField.latitude

*attribute* · *instance attribute*

```python
latitude: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L147-L147)

### particula.instruments.earthdata_optics.Merra2AerosolField.long_name

*attribute* · *instance attribute*

```python
long_name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L157-L157)

### particula.instruments.earthdata_optics.Merra2AerosolField.longitude

*attribute* · *instance attribute*

```python
longitude: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L148-L148)

### particula.instruments.earthdata_optics.Merra2AerosolField.model_level

*attribute* · *instance attribute*

```python
model_level: float | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L156-L156)

### particula.instruments.earthdata_optics.Merra2AerosolField.short_name

*attribute* · *instance attribute*

```python
short_name: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L152-L152)

### particula.instruments.earthdata_optics.Merra2AerosolField.source

*attribute* · *instance attribute*

```python
source: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L151-L151)

### particula.instruments.earthdata_optics.Merra2AerosolField.time_support

*attribute* · *instance attribute*

```python
time_support: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L150-L150)

### particula.instruments.earthdata_optics.Merra2AerosolField.time_utc

*attribute* · *instance attribute*

```python
time_utc: datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L149-L149)

### particula.instruments.earthdata_optics.Merra2AerosolField.units

*attribute* · *instance attribute*

```python
units: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L155-L155)

### particula.instruments.earthdata_optics.Merra2AerosolField.values

*attribute* · *instance attribute*

```python
values: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L146-L146)

### particula.instruments.earthdata_optics.Merra2AerosolField.variable

*attribute* · *instance attribute*

```python
variable: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L154-L154)

### particula.instruments.earthdata_optics.Merra2AerosolField.version

*attribute* · *instance attribute*

```python
version: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L153-L153)

### particula.instruments.earthdata_optics.Merra2AerosolField.__init__

*method*

```python
def __init__(values: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, time_utc: datetime, time_support: str, source: Path, short_name: str, version: str, variable: str, units: str, model_level: float | None, long_name: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L0-L0)

## particula.instruments.earthdata_optics._merra_timestamp

*function*

```python
def _merra_timestamp(coord, index)
```

Decode a valid MERRA-2 time coordinate as a UTC datetime.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L160-L190)

## particula.instruments.earthdata_optics._subset

*function*

```python
def _subset(shape, index, rows, columns)
```

Check the time or orbit index and resolve the two spatial slices.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L50-L54)

## particula.instruments.earthdata_optics._window

*function*

```python
def _window(selection: slice, size: int) -> slice
```

Resolve a contiguous nonempty selection in native grid coordinates.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L40-L47)

## particula.instruments.earthdata_optics.read_maiac_aod

*function*

```python
def read_maiac_aod(path: str | Path, *, orbit: int, rows: slice = _FULL_AXIS, columns: slice = _FULL_AXIS) -> ColumnOpticalDepth
```

Read clear-land, best-quality MCD19A2.061 optical depth at 550 nm.

**Parameters**

- `path` (`str | Path`) — Local HDF4 MAIAC tile, read with pyhdf.
- `orbit` (`int`) — Zero-based orbit index within the tile.
- `rows` (`slice`) (default: `_FULL_AXIS`) — Contiguous tile row indices. Defaults to all rows.
- `columns` (`slice`) (default: `_FULL_AXIS`) — Contiguous tile column indices. Defaults to all columns.

**Returns**

- (`ColumnOpticalDepth`) — Dimensionless AOD on the selected tile pixels, UTC overpass time
- (`ColumnOpticalDepth`) — and native grid metadata. Rejected pixels have NaN AOD and retain
- (`ColumnOpticalDepth`) — the original packed quality flags.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L57-L139)

## particula.instruments.earthdata_optics.read_merra2_aod

*function*

```python
def read_merra2_aod(path: str | Path, *, time_index: int, rows: slice = _FULL_AXIS, columns: slice = _FULL_AXIS) -> ColumnOpticalDepth
```

Read hourly or monthly MERRA-2 total extinction optical depth at 550 nm.

**Parameters**

- `path` (`str | Path`) — Local M2T1NXAER or M2TMNXAER version 5.12.4 file.
- `time_index` (`int`) — Zero-based index of the averaging period.
- `rows` (`slice`) (default: `_FULL_AXIS`) — Contiguous latitude indices. Defaults to all latitudes.
- `columns` (`slice`) (default: `_FULL_AXIS`) — Contiguous longitude indices. Defaults to all longitudes.

**Returns**

- (`ColumnOpticalDepth`) — Dimensionless TOTEXTTAU on latitude and longitude centers in
- (`ColumnOpticalDepth`) — degrees, with the archive UTC timestamp and averaging period.
- (`ColumnOpticalDepth`) — Missing cells are NaN.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L298-L339)

## particula.instruments.earthdata_optics.read_merra2_diagnostic

*function*

```python
def read_merra2_diagnostic(path: str | Path, *, variable: str, time_index: int, level_index: int | None = None, rows: slice = _FULL_AXIS, columns: slice = _FULL_AXIS) -> Merra2AerosolField
```

Read one MERRA-2 version 5.12.4 aerosol field on its native grid.

**Parameters**

- `path` (`str | Path`) — Local hourly or monthly diagnostics, budget or model-level file.
- `variable` (`str`) — Archive field name. M2T1NXAER and M2TMNXAER support TOTEXTTAU and species SMASS or CMASS for BC, OC, DU, SS and SO4. M2T1NXADG supplies signed mass fluxes. M2I3NVAER supplies mass mixing ratios, air density (AIRDENS) and pressure thickness (DELP).
- `time_index` (`int`) — Zero-based time index within the file.
- `level_index` (`int | None`) (default: `None`) — Zero-based native model level, required for M2I3NVAER. Omit for two-dimensional products.
- `rows` (`slice`) (default: `_FULL_AXIS`) — Contiguous latitude indices. Defaults to all latitudes.
- `columns` (`slice`) (default: `_FULL_AXIS`) — Contiguous longitude indices. Defaults to all longitudes.

**Returns**

- (`Merra2AerosolField`) — A latitude-by-longitude array with its native SI units, degree
- (`Merra2AerosolField`) — coordinates, UTC timestamp and time support. Missing cells are NaN.
- (`Merra2AerosolField`) — For model fields, model_level records the selected archive level.

**Raises**

- `ValueError` — Product version, variable, units, axes or indices
disagree with the selected diagnostic.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_optics.py#L203-L295)
