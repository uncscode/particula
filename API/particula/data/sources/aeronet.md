# particula.data.sources.aeronet

*module*

Retrieve AERONET V3 direct-sun and provisional lunar observations.

The service builds a CSV for each request. Preserve those original bytes
and the adjacent receipt to replay a particular retrieval.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L1-L1)

## particula.data.sources.aeronet._POLICY

*attribute* · *module attribute*

```python
_POLICY = 'https://aeronet.gsfc.nasa.gov/new_web/data_usage.html'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L20-L20)

## particula.data.sources.aeronet._SERVICE

*attribute* · *module attribute*

```python
_SERVICE = 'https://aeronet.gsfc.nasa.gov/cgi-bin/print_web_data_v3'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L19-L19)

## particula.data.sources.aeronet.AeronetQuery

*class* · *dataclass*

```python
class AeronetQuery
```

Select a Version 3 column aerosol product with explicit date bounds.

**Attributes**

- `start` (`str`) — First requested calendar date as YYYY-MM-DD.
- `end` (`str`) — Last requested calendar date as YYYY-MM-DD.
- `site` (`str | None`) — Exact archive site name. Choose either site or bbox.
- `bbox` (`tuple[float, float, float, float] | None`) — West, south, east, north bounds in decimal degrees.
- `product` (`str`) — AOD for spectral optical depth or SDA for spectral deconvolution retrievals.
- `level` (`str`) — Archive quality level, either 2.0 or 1.5 as a string.
- `averaging` (`str`) — Individual observations ("all") or daily means ("daily").
- `illumination` (`str`) — Direct sun ("solar") or provisional lunar AOD ("lunar").

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L23-L100)

### particula.data.sources.aeronet.AeronetQuery.averaging

*attribute* · *class attribute* · *instance attribute*

```python
averaging: str = 'all'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L45-L45)

### particula.data.sources.aeronet.AeronetQuery.bbox

*attribute* · *class attribute* · *instance attribute*

```python
bbox: tuple[float, float, float, float] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L42-L42)

### particula.data.sources.aeronet.AeronetQuery.end

*attribute* · *instance attribute*

```python
end: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L40-L40)

### particula.data.sources.aeronet.AeronetQuery.illumination

*attribute* · *class attribute* · *instance attribute*

```python
illumination: str = 'solar'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L46-L46)

### particula.data.sources.aeronet.AeronetQuery.level

*attribute* · *class attribute* · *instance attribute*

```python
level: str = '2.0'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L44-L44)

### particula.data.sources.aeronet.AeronetQuery.product

*attribute* · *class attribute* · *instance attribute*

```python
product: str = 'AOD'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L43-L43)

### particula.data.sources.aeronet.AeronetQuery.site

*attribute* · *class attribute* · *instance attribute*

```python
site: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L41-L41)

### particula.data.sources.aeronet.AeronetQuery.start

*attribute* · *instance attribute*

```python
start: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L39-L39)

### particula.data.sources.aeronet.AeronetQuery.url

*property*

```python
url: str
```

Return the anonymous request URL without contacting the archive.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L73-L100)

### particula.data.sources.aeronet.AeronetQuery.__init__

*method*

```python
def __init__(start: str, end: str, site: str | None = None, bbox: tuple[float, float, float, float] | None = None, product: str = 'AOD', level: str = '2.0', averaging: str = 'all', illumination: str = 'solar') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L0-L0)

### particula.data.sources.aeronet.AeronetQuery.__post_init__

*method*

```python
def __post_init__() -> None
```

Validate the date interval, selection and product combination.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L48-L70)

## particula.data.sources.aeronet.AeronetRow

*class* · *dataclass*

```python
class AeronetRow
```

One observation or daily mean in the archive's native column order.

**Attributes**

- `site` (`str`) — AERONET station reporting this row.
- `timestamp_utc` (`datetime`) — Time label supplied by the archive, timezone-aware.
- `columns` (`tuple[str, ...]`) — Original CSV field names including duplicate placeholders.
- `values` (`tuple[str, ...]`) — Unmodified cell strings aligned with columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L103-L134)

### particula.data.sources.aeronet.AeronetRow.columns

*attribute* · *instance attribute*

```python
columns: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L116-L116)

### particula.data.sources.aeronet.AeronetRow.site

*attribute* · *instance attribute*

```python
site: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L114-L114)

### particula.data.sources.aeronet.AeronetRow.timestamp_utc

*attribute* · *instance attribute*

```python
timestamp_utc: datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L115-L115)

### particula.data.sources.aeronet.AeronetRow.values

*attribute* · *instance attribute*

```python
values: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L117-L117)

### particula.data.sources.aeronet.AeronetRow.__init__

*method*

```python
def __init__(site: str, timestamp_utc: datetime, columns: tuple[str, ...], values: tuple[str, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L0-L0)

### particula.data.sources.aeronet.AeronetRow.numeric

*method*

```python
def numeric(name: str) -> float
```

Read a unique numerical field, mapping AERONET's -999 to NaN.

**Parameters**

- `name` (`str`) — Exact column name, such as AOD_500nm. Exact wavelength fields retain the units in their archive headers.

**Raises**

- `ValueError` — The column is absent, ambiguous or nonnumeric.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L119-L134)

## particula.data.sources.aeronet._check_header

*function*

```python
def _check_header(preamble, columns, query)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L198-L218)

## particula.data.sources.aeronet._inspect

*function*

```python
def _inspect(path: Path, query: AeronetQuery) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L221-L250)

## particula.data.sources.aeronet._rows

*function*

```python
def _rows(columns: tuple[str, ...], reader) -> Iterator[AeronetRow]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L155-L177)

## particula.data.sources.aeronet._table

*function*

```python
def _table(path: Path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L137-L152)

## particula.data.sources.aeronet.download_aeronet

*function*

```python
def download_aeronet(query: AeronetQuery, target: str | Path, *, expected_sha256: str | None = None) -> Path
```

Download and validate an original response before replacing the target.

**Parameters**

- `query` (`AeronetQuery`) — Site or regional selection, including product and date bounds.
- `target` (`str | Path`) — Local CSV path. Keep the adjacent provenance directory.
- `expected_sha256` (`str | None`) (default: `None`) — Optional digest from an earlier verified retrieval. Supply it to reject revised bytes for the same service URL.

**Returns**

- (`Path`) — The downloaded file path, with a receipt readable by verify_download.

**Raises**

- `ValueError` — The SHA-256 is malformed, or the response is empty,
malformed or inconsistent with the selection.
- `DownloadError` — The transfer fails or the replay digest differs.
- `OSError` — A local file or receipt cannot be written.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L253-L297)

## particula.data.sources.aeronet.read_aeronet

*function*

```python
def read_aeronet(path: str | Path) -> Iterator[AeronetRow]
```

Yield native CSV records, retaining every original wavelength column.

**Parameters**

- `path` (`str | Path`) — Local unmodified V3 service response with if_no_html=1.

**Yields**

- (`AeronetRow`) — A station record with the provider's UTC timestamp. Daily products
- (`AeronetRow`) — can include neighboring dates. Filter dates after reading if needed.

**Raises**

- `ValueError` — The archive has no observations or malformed rows.
- `OSError` — The file cannot be opened.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L180-L195)
