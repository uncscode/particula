# particula.data.sources

*module*

Authenticated archive access independent of optional provider SDKs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/__init__.py#L1-L1)

## particula.data.sources.CredentialError

*class*

```python
class CredentialError(RuntimeError)
```

Bases: `RuntimeError`

Re-exported from: `particula.data.sources.auth`

A provider credential is missing, invalid or inaccessible.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L15-L16)

## particula.data.sources.DownloadError

*class*

```python
class DownloadError(RuntimeError)
```

Bases: `RuntimeError`

Re-exported from: `particula.data.sources._http`

The provider request or file transfer failed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L22-L23)

## particula.data.sources.EarthdataFile

*class* · *dataclass*

```python
class EarthdataFile
```

Re-exported from: `particula.data.sources.earthdata`

A downloadable science asset with its CMR identifiers and UTC bounds.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L13-L25)

### particula.data.sources.EarthdataFile.citation

*attribute* · *instance attribute*

```python
citation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L24-L24)

### particula.data.sources.EarthdataFile.collection_id

*attribute* · *instance attribute*

```python
collection_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L19-L19)

### particula.data.sources.EarthdataFile.end

*attribute* · *instance attribute*

```python
end: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L22-L22)

### particula.data.sources.EarthdataFile.granule_id

*attribute* · *instance attribute*

```python
granule_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L18-L18)

### particula.data.sources.EarthdataFile.query

*attribute* · *instance attribute*

```python
query: dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L25-L25)

### particula.data.sources.EarthdataFile.start

*attribute* · *instance attribute*

```python
start: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L21-L21)

### particula.data.sources.EarthdataFile.title

*attribute* · *instance attribute*

```python
title: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L20-L20)

### particula.data.sources.EarthdataFile.url

*attribute* · *instance attribute*

```python
url: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L17-L17)

### particula.data.sources.EarthdataFile.version

*attribute* · *instance attribute*

```python
version: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L23-L23)

### particula.data.sources.EarthdataFile.__init__

*method*

```python
def __init__(url: str, granule_id: str, collection_id: str, title: str, start: str | None, end: str | None, version: str | None, citation: str, query: dict[str, str]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L0-L0)

## particula.data.sources.arm_environment_from_fields

*function*

```python
def arm_environment_from_fields(times_utc: ArrayLike, fields: Mapping[str, ArrayLike], units: Mapping[str, str], when: datetime, *, missing_values: Mapping[str, Sequence[float]] | None = None, other_saturation_ratios: Sequence[float] = (), water_index: int | None = None) -> EnvironmentData
```

Re-exported from: `particula.instruments.arm_met`

Construct one box at an exact timezone-aware observation time.

times_utc is a 1-D datetime64 array interpreted as UTC. Supply temp_mean
(degC), atmos_pressure (kPa), rh_mean (%) and their three qc_ fields on
the same axis. Mask or declare raw missing values before conversion.
Other species' saturation ratios follow model order with water removed.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_met.py#L37-L78)

## particula.data.sources.credential_status

*function*

```python
def credential_status(provider: str) -> str
```

Re-exported from: `particula.data.sources.auth`

Return the credential source without contacting the provider.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L107-L111)

## particula.data.sources.download_arm

*function*

```python
def download_arm(filename: str, target: str | Path) -> Path
```

Re-exported from: `particula.data.sources.providers`

Download one ARM Live archive filename to the supplied local path.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L41-L64)

## particula.data.sources.download_copernicus

*function*

```python
def download_copernicus(job_id: str, target: str | Path, *, wait_seconds: float = 3600) -> Path
```

Re-exported from: `particula.data.sources.providers`

Wait up to wait_seconds for an ADS job to become ready, then download.

Reuse the job identifier after an interruption or timeout. A zero wait
checks once and downloads immediately if the asset is ready.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L125-L186)

## particula.data.sources.download_earthdata

*function*

```python
def download_earthdata(url: str | EarthdataFile, target: str | Path) -> Path
```

Re-exported from: `particula.data.sources.providers`

Download by NASA URL, CMR search asset or single-asset granule ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L67-L106)

## particula.data.sources.list_arm_files

*function*

```python
def list_arm_files(datastream: str, start: str, end: str) -> list[str]
```

Re-exported from: `particula.data.sources.providers`

List ARM Live filenames for a datastream and provider date range.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L29-L38)

## particula.data.sources.login

*function*

```python
def login(provider: str, *, token: str | None = None, username: str | None = None) -> None
```

Re-exported from: `particula.data.sources.auth`

Save or replace one provider's token, prompting for omitted fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L114-L143)

## particula.data.sources.logout

*function*

```python
def logout(provider: str) -> None
```

Re-exported from: `particula.data.sources.auth`

Remove this provider's saved credential from the current OS account.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L146-L155)

## particula.data.sources.read_arm_environment

*function*

```python
def read_arm_environment(path: str | Path, when: datetime, *, other_saturation_ratios: Sequence[float] = (), water_index: int | None = None) -> EnvironmentData
```

Re-exported from: `particula.instruments.arm_met`

Read one exact UTC time from an ARM MET classic NetCDF file.

Requires a time coordinate in seconds since a reference epoch. Use
arm_environment_from_fields for arrays decoded by other file readers.

[View source](https://github.com/uncscode/particula/blob/main/particula/instruments/arm_met.py#L81-L124)

## particula.data.sources.search_earthdata

*function*

```python
def search_earthdata(collection_id: str | None = None, short_name: str | None = None, version: str | None = None, start: str, end: str, bounding_box: Sequence[float] | None = None, page_size: int = 100) -> Iterator[EarthdataFile]
```

Re-exported from: `particula.data.sources.earthdata`

Yield science files for a collection, UTC interval and optional region.

Supply a version-specific collection concept ID, or a short name and
version string (preserve leading zeros). Coordinates are west, south,
east, north in degrees. Pagination continues as results are consumed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthdata.py#L80-L117)

## particula.data.sources.submit_copernicus

*function*

```python
def submit_copernicus(collection: str, inputs: dict) -> str
```

Re-exported from: `particula.data.sources.providers`

Submit one ADS selection and return its resumable job identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L113-L122)

## particula.data.sources.verify_download

*function*

```python
def verify_download(target: str | Path) -> dict
```

Re-exported from: `particula.data.sources.provenance`

Hash a local file and return its matching receipt, or raise ValueError.

Copy the adjacent .particula-provenance directory with the data when
moving a download. Verification requires neither credentials nor network.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/provenance.py#L73-L99)

**Modules**

- `particula.data.sources.__main__`
- `particula.data.sources._http`
- `particula.data.sources.arm_met`
- `particula.data.sources.auth`
- `particula.data.sources.earthdata`
- `particula.data.sources.earthdata_catalog`
- `particula.data.sources.provenance`
- `particula.data.sources.providers`
