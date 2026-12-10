# particula.data.sources.nexrad

*module*

Retrieve NOAA NEXRAD Level II volumes for a station and UTC window.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L1-L1)

## particula.data.sources.nexrad._BUCKET

*attribute* · *module attribute*

```python
_BUCKET = 'https://unidata-nexrad-level2.s3.amazonaws.com'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L14-L14)

## particula.data.sources.nexrad._CITATION

*attribute* · *module attribute*

```python
_CITATION = 'NOAA National Weather Service Radar Operations Center (1991), NOAA Next Generation Radar (NEXRAD) Level 2 Base Data. NOAA NCEI.'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L15-L18)

## particula.data.sources.nexrad._DOI

*attribute* · *module attribute*

```python
_DOI = 'https://doi.org/10.7289/V5W9574V'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L19-L19)

## particula.data.sources.nexrad._EPOCH

*attribute* · *module attribute*

```python
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L26-L26)

## particula.data.sources.nexrad._HEADER

*attribute* · *module attribute*

```python
_HEADER = struct.Struct('>12sII4s')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L25-L25)

## particula.data.sources.nexrad._KEY

*attribute* · *module attribute*

```python
_KEY = re.compile('(?P<year>[0-9]{4})/(?P<month>[0-9]{2})/(?P<day>[0-9]{2})/(?P<station>[A-Z][A-Z0-9]{3})/(?P=station)(?P=year)(?P=month)(?P=day)_(?P<clock>[0-9]{6})(?:_V[0-9]{2})?(?:\\.gz)?')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L20-L24)

## particula.data.sources.nexrad.NexradVolume

*class* · *dataclass*

```python
class NexradVolume
```

Identify one archived Level II object for replay.

**Attributes**

- `key` (`str`) — Original NOAA archive key with UTC date, radar and filename.
- `size_bytes` (`int`) — Advertised object length in bytes.
- `etag` (`str`) — Unquoted S3 entity tag identifying the selected object.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L39-L74)

### particula.data.sources.nexrad.NexradVolume.etag

*attribute* · *instance attribute*

```python
etag: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L51-L51)

### particula.data.sources.nexrad.NexradVolume.key

*attribute* · *instance attribute*

```python
key: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L49-L49)

### particula.data.sources.nexrad.NexradVolume.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L50-L50)

### particula.data.sources.nexrad.NexradVolume.filename

*property*

```python
filename: str
```

Return the original archive basename, including any gzip suffix.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L72-L74)

### particula.data.sources.nexrad.NexradVolume.scan_time

*property*

```python
scan_time: datetime
```

Return the UTC volume start in the key, at one-second resolution.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L67-L69)

### particula.data.sources.nexrad.NexradVolume.station

*property*

```python
station: str
```

Return the four-character archive station ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L62-L64)

### particula.data.sources.nexrad.NexradVolume.__init__

*method*

```python
def __init__(key: str, size_bytes: int, etag: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L0-L0)

### particula.data.sources.nexrad.NexradVolume.__post_init__

*method*

```python
def __post_init__() -> None
```

Validate catalog records and saved selections before download.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L53-L59)

## particula.data.sources.nexrad._crc64_table

*function* · *cached*

```python
def _crc64_table() -> tuple[int, ...]
```

Build the reflected CRC-64/NVME byte table used by Amazon S3.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L166-L175)

## particula.data.sources.nexrad._crc64nvme

*function*

```python
def _crc64nvme(path: Path) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L178-L186)

## particula.data.sources.nexrad._header

*function*

```python
def _header(path: Path, volume: NexradVolume) -> dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L134-L163)

## particula.data.sources.nexrad._key_time

*function*

```python
def _key_time(key: str) -> datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L29-L36)

## particula.data.sources.nexrad._utc

*function*

```python
def _utc(value: str | datetime) -> datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L77-L81)

## particula.data.sources.nexrad.download_nexrad

*function*

```python
def download_nexrad(volume: NexradVolume, directory: str | Path, *, expected_sha256: str | None = None) -> Path
```

Fetch a selected original and verify its checksum and Archive II header.

**Parameters**

- `volume` (`NexradVolume`) — Entry from discovery or a saved selection.
- `directory` (`str | Path`) — Destination for the original archive filename.
- `expected_sha256` (`str | None`) (default: `None`) — Optional local SHA-256 recorded on a previous run.

**Returns**

- (`Path`) — Original file path. Its receipt includes key and header timestamps,
- (`Path`) — station, object identity and SHA-256. Older ARCHIVE2 files may lack
- (`Path`) — a header station and use a header time distinct from the key.

**Raises**

- `ValueError` — The digest or radar header is invalid or inconsistent.
- `DownloadError` — The object changed, the transfer failed, or the bytes
did not match the selected size or checksum.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L189-L250)

## particula.data.sources.nexrad.search_nexrad

*function*

```python
def search_nexrad(station: str, start: str | datetime, end: str | datetime) -> list[NexradVolume]
```

List archived volume starts in a half-open UTC interval.

**Parameters**

- `station` (`str`) — Four-character radar identifier, such as KIWA.
- `start` (`str | datetime`) — Inclusive timezone-aware start, as a datetime or ISO string.
- `end` (`str | datetime`) — Exclusive timezone-aware end. The interval may cross midnight.

**Returns**

- (`list[NexradVolume]`) — Volumes sorted by archive start and key. An empty list means the
- (`list[NexradVolume]`) — archive has no volume starts in the interval. A volume can contain
- (`list[NexradVolume]`) — rays acquired after the interval ends.

**Raises**

- `ValueError` — Malformed station, time interval or archive record.
- `DownloadError` — The archive listing failed or was incomplete.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L84-L131)
