# particula.data.sources.hrrr

*module*

Select instantaneous transport fields from NOAA's hourly HRRR archive.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L1-L1)

## particula.data.sources.hrrr._ARCHIVE

*attribute* · *module attribute*

```python
_ARCHIVE = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L11-L11)

## particula.data.sources.hrrr._CATALOG

*attribute* · *module attribute*

```python
_CATALOG = 'https://registry.opendata.aws/noaa-hrrr-pds/'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L12-L12)

## particula.data.sources.hrrr._PARAMETERS

*attribute* · *module attribute*

```python
_PARAMETERS = {'TMP': (0, 0), 'DPT': (0, 6), 'SPFH': (1, 0), 'RH': (1, 1), 'UGRD': (2, 2), 'VGRD': (2, 3), 'PRES': (3, 0), 'HGT': (3, 5)}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L14-L23)

## particula.data.sources.hrrr.HrrrMessage

*class* · *dataclass*

```python
class HrrrMessage
```

Identify one instantaneous GRIB2 field and its immutable selection.

**Attributes**

- `cycle` (`str`) — UTC model initialization in ISO format.
- `lead` (`int`) — Forecast lead in hours (zero denotes the analysis).
- `domain` (`str`) — Archive region, conus or alaska.
- `product` (`str`) — Hourly surface (wrfsfc) or pressure-level (wrfprs) product.
- `variable` (`str`) — NOAA inventory parameter mnemonic.
- `level` (`str`) — Exact inventory level, e.g. "10 m above ground" or "850 mb".
- `key` (`str`) — Original archive-relative parent GRIB2 filename and path.
- `etag` (`str`) — Quoted entity tag for conditional access to the parent object.
- `parent_size` (`int`) — Original parent file length in bytes.
- `index_sha256` (`str`) — SHA-256 of the original wgrib2 inventory bytes.
- `start` (`int`) — First byte in the parent, zero based and inclusive.
- `stop` (`int`) — Exclusive byte offset in the parent.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L26-L68)

### particula.data.sources.hrrr.HrrrMessage.cycle

*attribute* · *instance attribute*

```python
cycle: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L45-L45)

### particula.data.sources.hrrr.HrrrMessage.domain

*attribute* · *instance attribute*

```python
domain: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L47-L47)

### particula.data.sources.hrrr.HrrrMessage.etag

*attribute* · *instance attribute*

```python
etag: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L52-L52)

### particula.data.sources.hrrr.HrrrMessage.index_sha256

*attribute* · *instance attribute*

```python
index_sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L54-L54)

### particula.data.sources.hrrr.HrrrMessage.key

*attribute* · *instance attribute*

```python
key: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L51-L51)

### particula.data.sources.hrrr.HrrrMessage.lead

*attribute* · *instance attribute*

```python
lead: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L46-L46)

### particula.data.sources.hrrr.HrrrMessage.level

*attribute* · *instance attribute*

```python
level: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L50-L50)

### particula.data.sources.hrrr.HrrrMessage.parent_size

*attribute* · *instance attribute*

```python
parent_size: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L53-L53)

### particula.data.sources.hrrr.HrrrMessage.product

*attribute* · *instance attribute*

```python
product: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L48-L48)

### particula.data.sources.hrrr.HrrrMessage.start

*attribute* · *instance attribute*

```python
start: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L55-L55)

### particula.data.sources.hrrr.HrrrMessage.stop

*attribute* · *instance attribute*

```python
stop: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L56-L56)

### particula.data.sources.hrrr.HrrrMessage.variable

*attribute* · *instance attribute*

```python
variable: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L49-L49)

### particula.data.sources.hrrr.HrrrMessage.size_bytes

*property*

```python
size_bytes: int
```

Return the selected message length in bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L59-L61)

### particula.data.sources.hrrr.HrrrMessage.valid_time

*property*

```python
valid_time: str
```

Return the UTC instant represented by this field in ISO format.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L64-L68)

### particula.data.sources.hrrr.HrrrMessage.__init__

*method*

```python
def __init__(cycle: str, lead: int, domain: str, product: str, variable: str, level: str, key: str, etag: str, parent_size: int, index_sha256: str, start: int, stop: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L0-L0)

## particula.data.sources.hrrr._bounds

*function*

```python
def _bounds(index: bytes, size: int, stamp: str, lead: int, variable: str, level: str)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L87-L118)

## particula.data.sources.hrrr._inspect

*function*

```python
def _inspect(path: Path, message: HrrrMessage) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L197-L286)

## particula.data.sources.hrrr._level

*function*

```python
def _level(level: str) -> tuple[str, int]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L71-L84)

## particula.data.sources.hrrr.download_hrrr

*function*

```python
def download_hrrr(message: HrrrMessage, directory: str | Path, *, expected_sha256: str | None = None) -> Path
```

Fetch one original GRIB2 message and verify its field and times.

**Parameters**

- `message` (`HrrrMessage`) — Selection from preview_hrrr or its saved dataclass fields.
- `directory` (`str | Path`) — Local root for date- and domain-specific files.
- `expected_sha256` (`str | None`) (default: `None`) — Optional SHA-256 of the previously selected bytes.

**Returns**

- (`Path`) — Local GRIB2 path with an adjacent provenance receipt for offline replay.

**Raises**

- `ValueError` — Invalid checksum, selection, or missing ecCodes reader.
- `DownloadError` — Stale inventory, failed transfer, or incorrect field.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L289-L346)

## particula.data.sources.hrrr.preview_hrrr

*function*

```python
def preview_hrrr(cycle: str | datetime, lead: int, variable: str, level: str, *, domain: str = 'conus', product: str = 'wrfsfc') -> HrrrMessage
```

Locate one field without downloading its parent or payload.

**Parameters**

- `cycle` (`str | datetime`) — Timezone-aware initialization time on a whole UTC hour.
- `lead` (`int`) — Nonnegative integer forecast lead in hours.
- `variable` (`str`) — UGRD, VGRD, TMP, DPT, SPFH, RH, PRES or HGT.
- `level` (`str`) — NOAA inventory label for surface, height in m or pressure in mb.
- `domain` (`str`) (default: `'conus'`) — NOAA archive domain (conus or alaska).
- `product` (`str`) (default: `'wrfsfc'`) — Hourly surface (wrfsfc) or pressure-level (wrfprs) GRIB2.

**Returns**

- (`HrrrMessage`) — Replayable selection with byte bounds and identities of both sources.

**Raises**

- `ValueError` — Invalid request, absent field or ambiguous selection.
- `DownloadError` — Archive unavailable or inconsistent.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L121-L194)
