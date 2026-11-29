# particula.instruments.earthdata_station

*module*

Read SAFARI 2000 AERONET spectral aerosol optical depth by station.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L1-L1)

## particula.instruments.earthdata_station.StationOpticalDepth

*class* · *dataclass*

```python
class StationOpticalDepth
```

Dimensionless AOD by observation time and wavelength at one site.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L14-L26)

### particula.instruments.earthdata_station.StationOpticalDepth.latitude

*attribute* · *instance attribute*

```python
latitude: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L19-L19)

### particula.instruments.earthdata_station.StationOpticalDepth.longitude

*attribute* · *instance attribute*

```python
longitude: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L20-L20)

### particula.instruments.earthdata_station.StationOpticalDepth.member

*attribute* · *instance attribute*

```python
member: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L25-L25)

### particula.instruments.earthdata_station.StationOpticalDepth.quality_level

*attribute* · *instance attribute*

```python
quality_level: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L26-L26)

### particula.instruments.earthdata_station.StationOpticalDepth.site

*attribute* · *instance attribute*

```python
site: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L18-L18)

### particula.instruments.earthdata_station.StationOpticalDepth.source

*attribute* · *instance attribute*

```python
source: Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L24-L24)

### particula.instruments.earthdata_station.StationOpticalDepth.time_utc

*attribute* · *instance attribute*

```python
time_utc: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L21-L21)

### particula.instruments.earthdata_station.StationOpticalDepth.values

*attribute* · *instance attribute*

```python
values: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L23-L23)

### particula.instruments.earthdata_station.StationOpticalDepth.wavelength_nm

*attribute* · *instance attribute*

```python
wavelength_nm: np.ndarray
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L22-L22)

### particula.instruments.earthdata_station.StationOpticalDepth.__init__

*method*

```python
def __init__(site: str, latitude: float, longitude: float, time_utc: np.ndarray, wavelength_nm: np.ndarray, values: np.ndarray, source: Path, member: str, quality_level: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L0-L0)

## particula.instruments.earthdata_station.read_safari_aeronet

*function*

```python
def read_safari_aeronet(path: str | Path, *, member: str) -> StationOpticalDepth
```

Read quality-assured spectral optical depth for one SAFARI 2000 station.

**Parameters**

- `path` (`str | Path`) — Local SAFARI 2000 AERONET ZIP archive.
- `member` (`str`) — Exact station CSV member name from ZipFile.namelist().

**Returns**

- (`StationOpticalDepth`) — Dimensionless Level 2.0 AOD with shape (UTC observation, wavelength)
- (`StationOpticalDepth`) — and band centers in nm. Missing bands are NaN.

**Raises**

- `KeyError` — The selected member is absent.
- `ValueError` — The station header, quality level or spectral channels
cannot be identified.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/earthdata_station.py#L29-L96)
