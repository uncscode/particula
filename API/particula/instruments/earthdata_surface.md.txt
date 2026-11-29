# particula.instruments.earthdata_surface

*module*

Read GFED fire emissions and annual SEDAC surface fine particulate mass.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L1-L1)

## particula.instruments.earthdata_surface.FireEmissions

*class* · *dataclass*

```python
class FireEmissions
```

Monthly emitted species mass per unit area in kg m⁻².

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L36-L49)

### particula.instruments.earthdata_surface.FireEmissions.basis_region

*attribute* · *instance attribute*

```python
basis_region: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L44-L44)

### particula.instruments.earthdata_surface.FireEmissions.cell_area_m2

*attribute* · *instance attribute*

```python
cell_area_m2: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L41-L41)

### particula.instruments.earthdata_surface.FireEmissions.factors_source

*attribute* · *instance attribute*

```python
factors_source: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L49-L49)

### particula.instruments.earthdata_surface.FireEmissions.latitude

*attribute* · *instance attribute*

```python
latitude: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L42-L42)

### particula.instruments.earthdata_surface.FireEmissions.longitude

*attribute* · *instance attribute*

```python
longitude: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L43-L43)

### particula.instruments.earthdata_surface.FireEmissions.mass_per_area

*attribute* · *instance attribute*

```python
mass_per_area: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L40-L40)

### particula.instruments.earthdata_surface.FireEmissions.month

*attribute* · *instance attribute*

```python
month: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L47-L47)

### particula.instruments.earthdata_surface.FireEmissions.source

*attribute* · *instance attribute*

```python
source: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L48-L48)

### particula.instruments.earthdata_surface.FireEmissions.species

*attribute* · *instance attribute*

```python
species: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L45-L45)

### particula.instruments.earthdata_surface.FireEmissions.year

*attribute* · *instance attribute*

```python
year: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L46-L46)

### particula.instruments.earthdata_surface.FireEmissions.__init__

*method*

```python
def __init__(mass_per_area: np.ndarray, cell_area_m2: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, basis_region: np.ndarray, species: str, year: int, month: int, source: Path, factors_source: Path) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L0-L0)

## particula.instruments.earthdata_surface.SurfacePM

*class* · *dataclass*

```python
class SurfacePM
```

Annual mean mass concentration in kg m⁻³ with geographic coordinates.

Global grids have shape (latitude, longitude). U.S. component files have
one longitude, latitude and concentration per sampled grid cell.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L18-L33)

### particula.instruments.earthdata_surface.SurfacePM.latitude

*attribute* · *instance attribute*

```python
latitude: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L27-L27)

### particula.instruments.earthdata_surface.SurfacePM.longitude

*attribute* · *instance attribute*

```python
longitude: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L28-L28)

### particula.instruments.earthdata_surface.SurfacePM.member

*attribute* · *instance attribute*

```python
member: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L33-L33)

### particula.instruments.earthdata_surface.SurfacePM.resolution

*attribute* · *instance attribute*

```python
resolution: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L31-L31)

### particula.instruments.earthdata_surface.SurfacePM.source

*attribute* · *instance attribute*

```python
source: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L32-L32)

### particula.instruments.earthdata_surface.SurfacePM.species

*attribute* · *instance attribute*

```python
species: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L30-L30)

### particula.instruments.earthdata_surface.SurfacePM.values

*attribute* · *instance attribute*

```python
values: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L26-L26)

### particula.instruments.earthdata_surface.SurfacePM.year

*attribute* · *instance attribute*

```python
year: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L29-L29)

### particula.instruments.earthdata_surface.SurfacePM.__init__

*method*

```python
def __init__(values: np.ndarray, latitude: np.ndarray, longitude: np.ndarray, year: int, species: str, resolution: str, source: Path, member: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L0-L0)

## particula.instruments.earthdata_surface._member

*function*

```python
def _member(path: Path, suffix: str) -> Iterator[Path]
```

Yield the local file or extract the matching member temporarily.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L52-L67)

## particula.instruments.earthdata_surface.read_gfed_emissions

*function*

```python
def read_gfed_emissions(path: str | Path, factors: str | Path, *, species: str, month: int, rows: slice = _FULL_AXIS, columns: slice = _FULL_AXIS) -> FireEmissions
```

Compute monthly emitted species mass from GFED4.1s dry matter.

**Parameters**

- `path` (`str | Path`) — Originally named GFED4.1s annual HDF5 file.
- `factors` (`str | Path`) — GFED4_Emission_Factors_Summary.csv, in g of species per kg of dry matter for each of the six fire types.
- `species` (`str`) — Case-sensitive species label in the factors table.
- `month` (`int`) — Calendar month from 1 through 12.
- `rows` (`slice`) (default: `_FULL_AXIS`) — Contiguous grid row indices. Defaults to all rows.
- `columns` (`slice`) (default: `_FULL_AXIS`) — Contiguous grid column indices. Defaults to all columns.

**Returns**

- (`FireEmissions`) — Month-integrated emissions in kg m⁻², with native cell areas and
- (`FireEmissions`) — GFED basis-region IDs on the same grid. Multiply by cell area in
- (`FireEmissions`) — m² before summing emitted kilograms over a region.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L172-L235)

## particula.instruments.earthdata_surface.read_sedac_component

*function*

```python
def read_sedac_component(path: str | Path, *, start_row: int = 0, row_count: int | None = None) -> SurfacePM
```

Read annual U.S. PM₂.₅ estimates using pyreadr >= 0.5.9 and Polars.

**Parameters**

- `path` (`str | Path`) — SEDAC ZIP or originally named RDS for EC, NH4, NO3, OC or SO4. ZIP input requires temporary decompression.
- `start_row` (`int`) (default: `0`) — Zero-based index into the archive's cell records.
- `row_count` (`int | None`) (default: `None`) — Positive maximum number of records. Defaults to all remaining records.

**Returns**

- (`SurfacePM`) — One mass concentration in kg m⁻³ and one latitude/longitude pair
- (`SurfacePM`) — per sampled cell, with the species, year and native resolution.

**Raises**

- `ValueError` — The filename, columns or selected rows are invalid.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L114-L169)

## particula.instruments.earthdata_surface.read_sedac_pm25

*function*

```python
def read_sedac_pm25(path: str | Path, *, rows: slice = _FULL_AXIS, columns: slice = _FULL_AXIS) -> SurfacePM
```

Read annual global PM₂.₅ mass concentration from SEDAC V5.GL.04.

**Parameters**

- `path` (`str | Path`) — Original ZIP or extracted NetCDF file. An input ZIP is decompressed for each call.
- `rows` (`slice`) (default: `_FULL_AXIS`) — Contiguous latitude indices. Defaults to all rows.
- `columns` (`slice`) (default: `_FULL_AXIS`) — Contiguous longitude indices. Defaults to all columns.

**Returns**

- (`SurfacePM`) — Annual mean PM₂.₅ in kg m⁻³ on a latitude-by-longitude grid,
- (`SurfacePM`) — with degree coordinates, archive year and NaN for missing cells.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_surface.py#L70-L111)
