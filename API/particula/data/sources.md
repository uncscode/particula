# particula.data.sources

*module*

Scientific archive access independent of optional provider SDKs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/__init__.py#L1-L1)

## particula.data.sources.AeronetQuery

*class* · *dataclass*

```python
class AeronetQuery
```

Re-exported from: `particula.data.sources.aeronet`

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

### particula.data.sources.AeronetQuery.averaging

*attribute* · *class attribute* · *instance attribute*

```python
averaging: str = 'all'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L45-L45)

### particula.data.sources.AeronetQuery.bbox

*attribute* · *class attribute* · *instance attribute*

```python
bbox: tuple[float, float, float, float] | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L42-L42)

### particula.data.sources.AeronetQuery.end

*attribute* · *instance attribute*

```python
end: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L40-L40)

### particula.data.sources.AeronetQuery.illumination

*attribute* · *class attribute* · *instance attribute*

```python
illumination: str = 'solar'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L46-L46)

### particula.data.sources.AeronetQuery.level

*attribute* · *class attribute* · *instance attribute*

```python
level: str = '2.0'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L44-L44)

### particula.data.sources.AeronetQuery.product

*attribute* · *class attribute* · *instance attribute*

```python
product: str = 'AOD'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L43-L43)

### particula.data.sources.AeronetQuery.site

*attribute* · *class attribute* · *instance attribute*

```python
site: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L41-L41)

### particula.data.sources.AeronetQuery.start

*attribute* · *instance attribute*

```python
start: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L39-L39)

### particula.data.sources.AeronetQuery.url

*property*

```python
url: str
```

Return the anonymous request URL without contacting the archive.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L73-L100)

### particula.data.sources.AeronetQuery.__init__

*method*

```python
def __init__(start: str, end: str, site: str | None = None, bbox: tuple[float, float, float, float] | None = None, product: str = 'AOD', level: str = '2.0', averaging: str = 'all', illumination: str = 'solar') -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L0-L0)

### particula.data.sources.AeronetQuery.__post_init__

*method*

```python
def __post_init__() -> None
```

Validate the date interval, selection and product combination.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L48-L70)

## particula.data.sources.AeronetRow

*class* · *dataclass*

```python
class AeronetRow
```

Re-exported from: `particula.data.sources.aeronet`

One observation or daily mean in the archive's native column order.

**Attributes**

- `site` (`str`) — AERONET station reporting this row.
- `timestamp_utc` (`datetime`) — Time label supplied by the archive, timezone-aware.
- `columns` (`tuple[str, ...]`) — Original CSV field names including duplicate placeholders.
- `values` (`tuple[str, ...]`) — Unmodified cell strings aligned with columns.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L103-L134)

### particula.data.sources.AeronetRow.columns

*attribute* · *instance attribute*

```python
columns: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L116-L116)

### particula.data.sources.AeronetRow.site

*attribute* · *instance attribute*

```python
site: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L114-L114)

### particula.data.sources.AeronetRow.timestamp_utc

*attribute* · *instance attribute*

```python
timestamp_utc: datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L115-L115)

### particula.data.sources.AeronetRow.values

*attribute* · *instance attribute*

```python
values: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L117-L117)

### particula.data.sources.AeronetRow.__init__

*method*

```python
def __init__(site: str, timestamp_utc: datetime, columns: tuple[str, ...], values: tuple[str, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/aeronet.py#L0-L0)

### particula.data.sources.AeronetRow.numeric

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

## particula.data.sources.CredentialError

*class*

```python
class CredentialError(RuntimeError)
```

Bases: `RuntimeError`

Re-exported from: `particula.data.sources.auth`

A provider credential is missing, invalid or inaccessible.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L17-L18)

## particula.data.sources.DownloadError

*class*

```python
class DownloadError(RuntimeError)
```

Bases: `RuntimeError`

Re-exported from: `particula.data.sources._http`

The provider request or file transfer failed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_http.py#L23-L24)

## particula.data.sources.EarthcareAsset

*class* · *dataclass*

```python
class EarthcareAsset
```

Re-exported from: `particula.data.sources.earthcare`

One original HDF5 product identified by its full ESA processing ID.

**Attributes**

- `product_id` (`str`) — ESA identifier including baseline, sensing and processing timestamps, orbit and frame.
- `size_bytes` (`int | None`) — Advertised file length, if supplied.
- `doi` (`str`) — ESA product DOI for citation.
- `checksum` (`str | None`) — Optional STAC file checksum in hexadecimal multihash form.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L35-L79)

### particula.data.sources.EarthcareAsset.checksum

*attribute* · *class attribute* · *instance attribute*

```python
checksum: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L50-L50)

### particula.data.sources.EarthcareAsset.doi

*attribute* · *instance attribute*

```python
doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L49-L49)

### particula.data.sources.EarthcareAsset.product_id

*attribute* · *instance attribute*

```python
product_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L47-L47)

### particula.data.sources.EarthcareAsset.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L48-L48)

### particula.data.sources.EarthcareAsset.filename

*property*

```python
filename: str
```

Return the provider's original HDF5 basename.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L66-L68)

### particula.data.sources.EarthcareAsset.url

*property*

```python
url: str
```

Reconstruct the verified ESA data URL from the product ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L71-L79)

### particula.data.sources.EarthcareAsset.__init__

*method*

```python
def __init__(product_id: str, size_bytes: int | None, doi: str, checksum: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L0-L0)

### particula.data.sources.EarthcareAsset.__post_init__

*method*

```python
def __post_init__() -> None
```

Reject unsafe filenames, invalid lengths and unsupported digests.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L52-L63)

## particula.data.sources.EarthcarePair

*class* · *dataclass*

```python
class EarthcarePair
```

Re-exported from: `particula.data.sources.earthcare`

Two matched ATLID products and their shared observation metadata.

**Attributes**

- `extinction` (`EarthcareAsset`) — Extinction, backscatter and depolarization product.
- `classification` (`EarthcareAsset`) — Target classification product.
- `orbit` (`int`) — Absolute orbit number.
- `frame` (`str`) — One orbital segment, A through H.
- `baseline` (`str`) — Common two-letter ESA processing baseline.
- `start` (`str`) — Frame sensing start in ISO UTC.
- `end` (`str`) — Frame sensing end in ISO UTC.
- `bbox` (`tuple[float, float, float, float]`) — Requested west, south, east and north bounds in degrees.
- `terms` (`str`) — ESA terms for reuse of the two products.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L82-L137)

### particula.data.sources.EarthcarePair.baseline

*attribute* · *instance attribute*

```python
baseline: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L102-L102)

### particula.data.sources.EarthcarePair.bbox

*attribute* · *instance attribute*

```python
bbox: tuple[float, float, float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L105-L105)

### particula.data.sources.EarthcarePair.classification

*attribute* · *instance attribute*

```python
classification: EarthcareAsset
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L99-L99)

### particula.data.sources.EarthcarePair.end

*attribute* · *instance attribute*

```python
end: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L104-L104)

### particula.data.sources.EarthcarePair.extinction

*attribute* · *instance attribute*

```python
extinction: EarthcareAsset
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L98-L98)

### particula.data.sources.EarthcarePair.frame

*attribute* · *instance attribute*

```python
frame: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L101-L101)

### particula.data.sources.EarthcarePair.orbit

*attribute* · *instance attribute*

```python
orbit: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L100-L100)

### particula.data.sources.EarthcarePair.start

*attribute* · *instance attribute*

```python
start: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L103-L103)

### particula.data.sources.EarthcarePair.terms

*attribute* · *class attribute* · *instance attribute*

```python
terms: str = _TERMS
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L106-L106)

### particula.data.sources.EarthcarePair.__init__

*method*

```python
def __init__(extinction: EarthcareAsset, classification: EarthcareAsset, orbit: int, frame: str, baseline: str, start: str, end: str, bbox: tuple[float, float, float, float], terms: str = _TERMS) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L0-L0)

### particula.data.sources.EarthcarePair.__post_init__

*method*

```python
def __post_init__() -> None
```

Check both product IDs against the selection, including replay.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L108-L126)

### particula.data.sources.EarthcarePair.from_dict

*method* · *classmethod*

```python
def from_dict(record: dict) -> EarthcarePair
```

Restore a saved search result without repeating the catalog query.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L128-L137)

## particula.data.sources.EarthcareProfiles

*class* · *dataclass*

```python
class EarthcareProfiles
```

Re-exported from: `particula.data.sources._earthcare_profiles`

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

### particula.data.sources.EarthcareProfiles.classification

*attribute* · *instance attribute*

```python
classification: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L51-L51)

### particula.data.sources.EarthcareProfiles.classification_flags

*attribute* · *instance attribute*

```python
classification_flags: dict[str, NDArray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L53-L53)

### particula.data.sources.EarthcareProfiles.extinction

*attribute* · *instance attribute*

```python
extinction: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L50-L50)

### particula.data.sources.EarthcareProfiles.extinction_flags

*attribute* · *instance attribute*

```python
extinction_flags: dict[str, NDArray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L52-L52)

### particula.data.sources.EarthcareProfiles.height

*attribute* · *instance attribute*

```python
height: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L49-L49)

### particula.data.sources.EarthcareProfiles.indices

*attribute* · *instance attribute*

```python
indices: NDArray[np.intp]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L44-L44)

### particula.data.sources.EarthcareProfiles.latitude

*attribute* · *instance attribute*

```python
latitude: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L47-L47)

### particula.data.sources.EarthcareProfiles.longitude

*attribute* · *instance attribute*

```python
longitude: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L48-L48)

### particula.data.sources.EarthcareProfiles.pair

*attribute* · *instance attribute*

```python
pair: EarthcarePair
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L42-L42)

### particula.data.sources.EarthcareProfiles.resolution

*attribute* · *instance attribute*

```python
resolution: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L43-L43)

### particula.data.sources.EarthcareProfiles.time

*attribute* · *instance attribute*

```python
time: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L45-L45)

### particula.data.sources.EarthcareProfiles.time_units

*attribute* · *instance attribute*

```python
time_units: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L46-L46)

### particula.data.sources.EarthcareProfiles.__init__

*method*

```python
def __init__(pair: EarthcarePair, resolution: str, indices: NDArray[np.intp], time: NDArray[np.float64], time_units: str, latitude: NDArray[np.float64], longitude: NDArray[np.float64], height: NDArray[np.float64], extinction: NDArray[np.float64], classification: NDArray[np.float64], extinction_flags: dict[str, NDArray], classification_flags: dict[str, NDArray]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_earthcare_profiles.py#L0-L0)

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

## particula.data.sources.EbasRecord

*class* · *dataclass*

```python
class EbasRecord
```

Re-exported from: `particula.data.sources.ebas`

A DOI-addressed original from the ACTRIS metadata catalog.

**Attributes**

- `doi` (`str`) — HTTPS DOI of a specific EBAS dataset.
- `facility` (`str`) — ACTRIS facility identifier.
- `instrument` (`str`) — Selected mobility instrument name.
- `start` (`str`) — Catalog coverage start in UTC, in ISO format.
- `end` (`str`) — Catalog coverage end in UTC, in ISO format.
- `revision` (`str`) — Catalog content revision timestamp.
- `size_bytes` (`int | None`) — Original NetCDF file size when advertised.
- `citation` (`str`) — Provider's suggested dataset attribution.
- `license` (`str`) — Catalog reuse license.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L17-L65)

### particula.data.sources.EbasRecord.citation

*attribute* · *instance attribute*

```python
citation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L40-L40)

### particula.data.sources.EbasRecord.doi

*attribute* · *instance attribute*

```python
doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L33-L33)

### particula.data.sources.EbasRecord.end

*attribute* · *instance attribute*

```python
end: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L37-L37)

### particula.data.sources.EbasRecord.facility

*attribute* · *instance attribute*

```python
facility: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L34-L34)

### particula.data.sources.EbasRecord.instrument

*attribute* · *instance attribute*

```python
instrument: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L35-L35)

### particula.data.sources.EbasRecord.license

*attribute* · *instance attribute*

```python
license: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L41-L41)

### particula.data.sources.EbasRecord.revision

*attribute* · *instance attribute*

```python
revision: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L38-L38)

### particula.data.sources.EbasRecord.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L39-L39)

### particula.data.sources.EbasRecord.start

*attribute* · *instance attribute*

```python
start: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L36-L36)

### particula.data.sources.EbasRecord.filename

*property*

```python
filename: str
```

Return the provider's original NetCDF filename.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L57-L59)

### particula.data.sources.EbasRecord.url

*property*

```python
url: str
```

Return the public NILU THREDDS file URL for this DOI.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L62-L65)

### particula.data.sources.EbasRecord.__init__

*method*

```python
def __init__(doi: str, facility: str, instrument: str, start: str, end: str, revision: str, size_bytes: int | None, citation: str, license: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L0-L0)

### particula.data.sources.EbasRecord.__post_init__

*method*

```python
def __post_init__() -> None
```

Validate archive identity before using a saved selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L43-L54)

## particula.data.sources.EbasSpectrum

*class* · *dataclass*

```python
class EbasSpectrum
```

Re-exported from: `particula.data.sources._ebas_spectrum`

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

### particula.data.sources.EbasSpectrum.bin_metadata

*attribute* · *instance attribute*

```python
bin_metadata: tuple[dict, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L84-L84)

### particula.data.sources.EbasSpectrum.citation

*attribute* · *instance attribute*

```python
citation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L86-L86)

### particula.data.sources.EbasSpectrum.diameter_bounds_nm

*attribute* · *instance attribute*

```python
diameter_bounds_nm: NDArray[np.float64] | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L80-L80)

### particula.data.sources.EbasSpectrum.diameter_nm

*attribute* · *instance attribute*

```python
diameter_nm: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L79-L79)

### particula.data.sources.EbasSpectrum.dndlog10

*attribute* · *instance attribute*

```python
dndlog10: NDArray[np.float64]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L81-L81)

### particula.data.sources.EbasSpectrum.doi

*attribute* · *instance attribute*

```python
doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L85-L85)

### particula.data.sources.EbasSpectrum.end

*attribute* · *instance attribute*

```python
end: datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L78-L78)

### particula.data.sources.EbasSpectrum.flags

*attribute* · *instance attribute*

```python
flags: NDArray[np.integer]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L83-L83)

### particula.data.sources.EbasSpectrum.instrument

*attribute* · *instance attribute*

```python
instrument: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L89-L89)

### particula.data.sources.EbasSpectrum.license

*attribute* · *instance attribute*

```python
license: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L87-L87)

### particula.data.sources.EbasSpectrum.start

*attribute* · *instance attribute*

```python
start: datetime
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L77-L77)

### particula.data.sources.EbasSpectrum.station

*attribute* · *instance attribute*

```python
station: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L88-L88)

### particula.data.sources.EbasSpectrum.units

*attribute* · *instance attribute*

```python
units: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L82-L82)

### particula.data.sources.EbasSpectrum.__init__

*method*

```python
def __init__(start: datetime, end: datetime, diameter_nm: NDArray[np.float64], diameter_bounds_nm: NDArray[np.float64] | None, dndlog10: NDArray[np.float64], units: str, flags: NDArray[np.integer], bin_metadata: tuple[dict, ...], doi: str, citation: str, license: str, station: str, instrument: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L0-L0)

### particula.data.sources.EbasSpectrum.integrated_number

*method*

```python
def integrated_number() -> float
```

Sum dN/dlog10(D) times each reported log10 width, in cm⁻³.

**Raises**

- `ValueError` — Bounds are unavailable or a bin is flagged or missing.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_ebas_spectrum.py#L91-L102)

## particula.data.sources.HrrrMessage

*class* · *dataclass*

```python
class HrrrMessage
```

Re-exported from: `particula.data.sources.hrrr`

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

### particula.data.sources.HrrrMessage.cycle

*attribute* · *instance attribute*

```python
cycle: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L45-L45)

### particula.data.sources.HrrrMessage.domain

*attribute* · *instance attribute*

```python
domain: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L47-L47)

### particula.data.sources.HrrrMessage.etag

*attribute* · *instance attribute*

```python
etag: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L52-L52)

### particula.data.sources.HrrrMessage.index_sha256

*attribute* · *instance attribute*

```python
index_sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L54-L54)

### particula.data.sources.HrrrMessage.key

*attribute* · *instance attribute*

```python
key: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L51-L51)

### particula.data.sources.HrrrMessage.lead

*attribute* · *instance attribute*

```python
lead: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L46-L46)

### particula.data.sources.HrrrMessage.level

*attribute* · *instance attribute*

```python
level: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L50-L50)

### particula.data.sources.HrrrMessage.parent_size

*attribute* · *instance attribute*

```python
parent_size: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L53-L53)

### particula.data.sources.HrrrMessage.product

*attribute* · *instance attribute*

```python
product: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L48-L48)

### particula.data.sources.HrrrMessage.start

*attribute* · *instance attribute*

```python
start: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L55-L55)

### particula.data.sources.HrrrMessage.stop

*attribute* · *instance attribute*

```python
stop: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L56-L56)

### particula.data.sources.HrrrMessage.variable

*attribute* · *instance attribute*

```python
variable: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L49-L49)

### particula.data.sources.HrrrMessage.size_bytes

*property*

```python
size_bytes: int
```

Return the selected message length in bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L59-L61)

### particula.data.sources.HrrrMessage.valid_time

*property*

```python
valid_time: str
```

Return the UTC instant represented by this field in ISO format.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L64-L68)

### particula.data.sources.HrrrMessage.__init__

*method*

```python
def __init__(cycle: str, lead: int, domain: str, product: str, variable: str, level: str, key: str, etag: str, parent_size: int, index_sha256: str, start: int, stop: int) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/hrrr.py#L0-L0)

## particula.data.sources.NexradVolume

*class* · *dataclass*

```python
class NexradVolume
```

Re-exported from: `particula.data.sources.nexrad`

Identify one archived Level II object for replay.

**Attributes**

- `key` (`str`) — Original NOAA archive key with UTC date, radar and filename.
- `size_bytes` (`int`) — Advertised object length in bytes.
- `etag` (`str`) — Unquoted S3 entity tag identifying the selected object.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L39-L74)

### particula.data.sources.NexradVolume.etag

*attribute* · *instance attribute*

```python
etag: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L51-L51)

### particula.data.sources.NexradVolume.key

*attribute* · *instance attribute*

```python
key: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L49-L49)

### particula.data.sources.NexradVolume.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L50-L50)

### particula.data.sources.NexradVolume.filename

*property*

```python
filename: str
```

Return the original archive basename, including any gzip suffix.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L72-L74)

### particula.data.sources.NexradVolume.scan_time

*property*

```python
scan_time: datetime
```

Return the UTC volume start in the key, at one-second resolution.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L67-L69)

### particula.data.sources.NexradVolume.station

*property*

```python
station: str
```

Return the four-character archive station ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L62-L64)

### particula.data.sources.NexradVolume.__init__

*method*

```python
def __init__(key: str, size_bytes: int, etag: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L0-L0)

### particula.data.sources.NexradVolume.__post_init__

*method*

```python
def __post_init__() -> None
```

Validate catalog records and saved selections before download.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/nexrad.py#L53-L59)

## particula.data.sources.PangaeaAsset

*class* · *dataclass*

```python
class PangaeaAsset
```

Re-exported from: `particula.data.sources.pangaea`

Identify an original table export or a file linked in a data matrix.

**Attributes**

- `filename` (`str`) — Provider filename including all extensions.
- `url` (`str`) — HTTPS address of the selected original.
- `size_bytes` (`int | None`) — Exact Content-Length for a named preview, when supplied.
- `md5` (`str | None`) — Hex digest from the provider's Content-MD5 header, if present.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L22-L36)

### particula.data.sources.PangaeaAsset.filename

*attribute* · *instance attribute*

```python
filename: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L33-L33)

### particula.data.sources.PangaeaAsset.md5

*attribute* · *class attribute* · *instance attribute*

```python
md5: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L36-L36)

### particula.data.sources.PangaeaAsset.size_bytes

*attribute* · *class attribute* · *instance attribute*

```python
size_bytes: int | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L35-L35)

### particula.data.sources.PangaeaAsset.url

*attribute* · *instance attribute*

```python
url: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L34-L34)

### particula.data.sources.PangaeaAsset.__init__

*method*

```python
def __init__(filename: str, url: str, size_bytes: int | None = None, md5: str | None = None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L0-L0)

## particula.data.sources.PangaeaRecord

*class* · *dataclass*

```python
class PangaeaRecord
```

Re-exported from: `particula.data.sources.pangaea`

Describe one DOI without transferring its observations.

**Attributes**

- `doi` (`str`) — Canonical dataset DOI.
- `kind` (`str`) — One of series, table, file-inventory or unsupported.
- `citation` (`str`) — Dataset authors, year, title, publisher and persistent DOI.
- `license` (`str | None`) — License URI or provider label, when available.
- `access` (`str`) — Archive access condition, or unknown if omitted.
- `parent_doi` (`str | None`) — Publication series DOI when supplied by the child.
- `children` (`tuple[str, ...]`) — Dataset DOIs listed by a series, in archive order.
- `assets` (`tuple[PangaeaAsset, ...]`) — Table export and/or hosted originals available for selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L39-L61)

### particula.data.sources.PangaeaRecord.access

*attribute* · *instance attribute*

```python
access: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L58-L58)

### particula.data.sources.PangaeaRecord.assets

*attribute* · *instance attribute*

```python
assets: tuple[PangaeaAsset, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L61-L61)

### particula.data.sources.PangaeaRecord.children

*attribute* · *instance attribute*

```python
children: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L60-L60)

### particula.data.sources.PangaeaRecord.citation

*attribute* · *instance attribute*

```python
citation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L56-L56)

### particula.data.sources.PangaeaRecord.doi

*attribute* · *instance attribute*

```python
doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L54-L54)

### particula.data.sources.PangaeaRecord.kind

*attribute* · *instance attribute*

```python
kind: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L55-L55)

### particula.data.sources.PangaeaRecord.license

*attribute* · *instance attribute*

```python
license: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L57-L57)

### particula.data.sources.PangaeaRecord.parent_doi

*attribute* · *instance attribute*

```python
parent_doi: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L59-L59)

### particula.data.sources.PangaeaRecord.__init__

*method*

```python
def __init__(doi: str, kind: str, citation: str, license: str | None, access: str, parent_doi: str | None, children: tuple[str, ...], assets: tuple[PangaeaAsset, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L0-L0)

## particula.data.sources.TerrainTile

*class* · *dataclass*

```python
class TerrainTile
```

Re-exported from: `particula.data.sources.usgs_3dep`

One dated USGS GeoTIFF with bounds in degrees and size in bytes.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L42-L99)

### particula.data.sources.TerrainTile.bounds

*attribute* · *instance attribute*

```python
bounds: tuple[float, float, float, float]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L50-L50)

### particula.data.sources.TerrainTile.checksum

*attribute* · *class attribute* · *instance attribute*

```python
checksum: dict | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L55-L55)

### particula.data.sources.TerrainTile.citation

*attribute* · *instance attribute*

```python
citation: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L52-L52)

### particula.data.sources.TerrainTile.download_url

*attribute* · *instance attribute*

```python
download_url: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L47-L47)

### particula.data.sources.TerrainTile.mask_url

*attribute* · *class attribute* · *instance attribute*

```python
mask_url: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L54-L54)

### particula.data.sources.TerrainTile.modified

*attribute* · *instance attribute*

```python
modified: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L49-L49)

### particula.data.sources.TerrainTile.publication_date

*attribute* · *instance attribute*

```python
publication_date: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L48-L48)

### particula.data.sources.TerrainTile.resolution_arcsec

*attribute* · *class attribute* · *instance attribute*

```python
resolution_arcsec: int = 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L56-L56)

### particula.data.sources.TerrainTile.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L51-L51)

### particula.data.sources.TerrainTile.source_id

*attribute* · *instance attribute*

```python
source_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L46-L46)

### particula.data.sources.TerrainTile.vendor_metadata_url

*attribute* · *class attribute* · *instance attribute*

```python
vendor_metadata_url: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L53-L53)

### particula.data.sources.TerrainTile.edition

*property*

```python
edition: str
```

Provider edition date encoded in the original filename.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L92-L94)

### particula.data.sources.TerrainTile.filename

*property*

```python
filename: str
```

Original provider filename.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L82-L84)

### particula.data.sources.TerrainTile.metadata_url

*property*

```python
metadata_url: str
```

Edition-specific XML in USGS's staged-products archive.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L97-L99)

### particula.data.sources.TerrainTile.tile_id

*property*

```python
tile_id: str
```

Geographic tile key, shared by editions.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L87-L89)

### particula.data.sources.TerrainTile.__init__

*method*

```python
def __init__(source_id: str, download_url: str, publication_date: str, modified: str | None, bounds: tuple[float, float, float, float], size_bytes: int | None, citation: str, vendor_metadata_url: str | None = None, mask_url: str | None = None, checksum: dict | None = None, resolution_arcsec: int = 1) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L0-L0)

### particula.data.sources.TerrainTile.__post_init__

*method*

```python
def __post_init__()
```

Check edition identity before consuming catalog or saved JSON.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L58-L79)

## particula.data.sources.WorldCoverTile

*class* · *dataclass*

```python
class WorldCoverTile
```

Re-exported from: `particula.data.sources.worldcover`

Identify an original Map GeoTIFF for replay.

**Attributes**

- `tile_id` (`str`) — Southwest corner identifier, for example N33W114.
- `year` (`int`) — Land-cover observation year.
- `version` (`str`) — Archive algorithm version.
- `size_bytes` (`int`) — Exact size in the ESA public bucket, in bytes.
- `etag` (`str`) — Unquoted S3 entity tag identifying the listed object.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L43-L86)

### particula.data.sources.WorldCoverTile.etag

*attribute* · *instance attribute*

```python
etag: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L59-L59)

### particula.data.sources.WorldCoverTile.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L58-L58)

### particula.data.sources.WorldCoverTile.tile_id

*attribute* · *instance attribute*

```python
tile_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L55-L55)

### particula.data.sources.WorldCoverTile.version

*attribute* · *instance attribute*

```python
version: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L57-L57)

### particula.data.sources.WorldCoverTile.year

*attribute* · *instance attribute*

```python
year: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L56-L56)

### particula.data.sources.WorldCoverTile.bounds

*property*

```python
bounds: tuple[int, int, int, int]
```

Return west, south, east and north tile edges in WGS84 degrees.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L71-L73)

### particula.data.sources.WorldCoverTile.filename

*property*

```python
filename: str
```

Return the original Map GeoTIFF filename.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L76-L81)

### particula.data.sources.WorldCoverTile.url

*property*

```python
url: str
```

Return the public HTTPS address for this edition and layer.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L84-L86)

### particula.data.sources.WorldCoverTile.__init__

*method*

```python
def __init__(tile_id: str, year: int, version: str, size_bytes: int, etag: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L0-L0)

### particula.data.sources.WorldCoverTile.__post_init__

*method*

```python
def __post_init__() -> None
```

Check edition and object identity, including saved selections.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L61-L68)

## particula.data.sources.ZenodoFile

*class* · *dataclass*

```python
class ZenodoFile
```

Re-exported from: `particula.data.sources.zenodo`

Describe an original file available in a published version.

**Attributes**

- `filename` (`str`) — Exact archive filename, including its extension and spaces.
- `size_bytes` (`int`) — Advertised length in bytes. An empty file has size zero.
- `checksum` (`str`) — Provider checksum as `md5:` followed by 32 hex digits.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L27-L39)

### particula.data.sources.ZenodoFile.checksum

*attribute* · *instance attribute*

```python
checksum: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L39-L39)

### particula.data.sources.ZenodoFile.filename

*attribute* · *instance attribute*

```python
filename: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L37-L37)

### particula.data.sources.ZenodoFile.size_bytes

*attribute* · *instance attribute*

```python
size_bytes: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L38-L38)

### particula.data.sources.ZenodoFile.__init__

*method*

```python
def __init__(filename: str, size_bytes: int, checksum: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L0-L0)

## particula.data.sources.ZenodoRecord

*class* · *dataclass*

```python
class ZenodoRecord
```

Re-exported from: `particula.data.sources.zenodo`

Identify one published dataset version and its downloadable files.

**Attributes**

- `record_id` (`str`) — Numeric ID of this version as a string. Use it for replay.
- `doi` (`str`) — DOI assigned to the version, suitable for citing the input.
- `concept_doi` (`str`) — DOI shared by the dataset's versions.
- `title` (`str`) — Dataset title supplied by the depositor.
- `creators` (`tuple[str, ...]`) — Creator names in the order listed in the record.
- `license` (`str | None`) — Archive license identifier, or None when absent.
- `files` (`tuple[ZenodoFile, ...]`) — Available files in archive order. May be empty.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L42-L62)

### particula.data.sources.ZenodoRecord.concept_doi

*attribute* · *instance attribute*

```python
concept_doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L58-L58)

### particula.data.sources.ZenodoRecord.creators

*attribute* · *instance attribute*

```python
creators: tuple[str, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L60-L60)

### particula.data.sources.ZenodoRecord.doi

*attribute* · *instance attribute*

```python
doi: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L57-L57)

### particula.data.sources.ZenodoRecord.files

*attribute* · *instance attribute*

```python
files: tuple[ZenodoFile, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L62-L62)

### particula.data.sources.ZenodoRecord.license

*attribute* · *instance attribute*

```python
license: str | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L61-L61)

### particula.data.sources.ZenodoRecord.record_id

*attribute* · *instance attribute*

```python
record_id: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L56-L56)

### particula.data.sources.ZenodoRecord.title

*attribute* · *instance attribute*

```python
title: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L59-L59)

### particula.data.sources.ZenodoRecord.__init__

*method*

```python
def __init__(record_id: str, doi: str, concept_doi: str, title: str, creators: tuple[str, ...], license: str | None, files: tuple[ZenodoFile, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L0-L0)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L113-L117)

## particula.data.sources.download_aeronet

*function*

```python
def download_aeronet(query: AeronetQuery, target: str | Path, *, expected_sha256: str | None = None) -> Path
```

Re-exported from: `particula.data.sources.aeronet`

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

## particula.data.sources.download_arm

*function*

```python
def download_arm(filename: str, target: str | Path) -> Path
```

Re-exported from: `particula.data.sources.providers`

Download one ARM Live archive filename to the supplied local path.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L42-L65)

## particula.data.sources.download_copernicus

*function*

```python
def download_copernicus(job_id: str, target: str | Path, *, wait_seconds: float = 3600) -> Path
```

Re-exported from: `particula.data.sources.providers`

Wait up to wait_seconds for an ADS job to become ready, then download.

Reuse the job identifier after an interruption or timeout. A zero wait
checks once and downloads immediately if the asset is ready.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L249-L310)

## particula.data.sources.download_e3sm_inputs

*function*

```python
def download_e3sm_inputs(directory: str | Path) -> list[Path]
```

Re-exported from: `particula.data.sources.e3sm`

Retrieve missing originals from the public E3SM input archive.

**Parameters**

- `directory` (`str | Path`) — Destination inputdata root. Existing files must match the manifest. A retry reuses previously verified files.

**Returns**

- (`list[Path]`) — Paths of all 16 originals in manifest order. Newly downloaded files
- (`list[Path]`) — have adjacent Particula provenance receipts.

**Raises**

- `ValueError` — An existing file differs from the pinned content.
- `DownloadError` — A transfer failed or did not match its byte or hash pin.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/e3sm.py#L52-L96)

## particula.data.sources.download_earthcare

*function*

```python
def download_earthcare(pair: EarthcarePair, directory: str | Path) -> tuple[Path, Path]
```

Re-exported from: `particula.data.sources.earthcare`

Retrieve the two ESA originals with an EO Sign In MAAP access token.

**Parameters**

- `pair` (`EarthcarePair`) — Selected catalog pair, optionally restored from saved JSON.
- `directory` (`str | Path`) — Destination for original filenames and SHA-256 receipts.

**Returns**

- (`Path`) — Extinction and classification paths, in that order. Each verified
- (`Path`) — original has its own receipt, even if the second transfer fails.
- (`tuple[Path, Path]`) — One access token covers both transfers. Retry the pair if it expires.

**Raises**

- `ValueError` — The optional HDF5 reader is missing.
- `CredentialError` — Missing MAAP access token.
- `DownloadError` — Archive access, content, size or digest check failed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L287-L343)

## particula.data.sources.download_earthdata

*function*

```python
def download_earthdata(url: str | EarthdataFile, target: str | Path) -> Path
```

Re-exported from: `particula.data.sources.providers`

Download by NASA URL, CMR search asset or single-asset granule ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L188-L230)

## particula.data.sources.download_ebas

*function*

```python
def download_ebas(record: EbasRecord, directory: str | Path, *, expected_sha256: str | None = None) -> Path
```

Re-exported from: `particula.data.sources.ebas`

Download the original NetCDF and check its DOI, Level 2 and instrument.

**Parameters**

- `record` (`EbasRecord`) — ACTRIS record returned by search_ebas or saved for replay.
- `directory` (`str | Path`) — Destination directory for the original EBAS filename.
- `expected_sha256` (`str | None`) (default: `None`) — Optional 64-character digest from a prior retrieval.

**Returns**

- (`Path`) — Verified local file with an adjacent provenance receipt containing
- (`Path`) — its catalog revision, attribution, native file version and SHA-256.

**Raises**

- `ValueError` — Invalid digest, reader unavailable or wrong science file.
- `DownloadError` — Transfer or checksum validation failed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L188-L246)

## particula.data.sources.download_hrrr

*function*

```python
def download_hrrr(message: HrrrMessage, directory: str | Path, *, expected_sha256: str | None = None) -> Path
```

Re-exported from: `particula.data.sources.hrrr`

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

## particula.data.sources.download_nexrad

*function*

```python
def download_nexrad(volume: NexradVolume, directory: str | Path, *, expected_sha256: str | None = None) -> Path
```

Re-exported from: `particula.data.sources.nexrad`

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

## particula.data.sources.download_pangaea

*function*

```python
def download_pangaea(doi: str, directory: str | Path, *, filename: str | None = None, expected_sha256: str | None = None) -> Path
```

Re-exported from: `particula.data.sources.pangaea`

Download one original and record its attribution and byte identity.

**Parameters**

- `doi` (`str`) — Explicit dataset or child DOI. Select a child before downloading data from a publication series.
- `directory` (`str | Path`) — Destination root. Each dataset uses its numeric ID as a subdirectory and retains the original filename.
- `filename` (`str | None`) (default: `None`) — Exact name from the preview. Optional for a plain table.
- `expected_sha256` (`str | None`) (default: `None`) — Optional SHA-256 from a trusted earlier download.

**Returns**

- (`Path`) — Path to the complete original with an adjacent verification receipt.

**Raises**

- `ValueError` — Invalid or ambiguous selection, DOI, metadata or digest.
- `DownloadError` — Access denied, transfer failure or digest mismatch.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L251-L311)

## particula.data.sources.download_usgs_3dep

*function*

```python
def download_usgs_3dep(tile: TerrainTile | str, target: str | Path) -> Path
```

Re-exported from: `particula.data.sources.usgs_3dep`

Download a dated tile and companion metadata and return its TIFF path.

Pass a search result or ScienceBase edition ID and a local TIFF filename.
Existing originals are verified before reuse. The public USGS archive
requires no credentials.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L224-L234)

## particula.data.sources.download_usgs_3dep_selection

*function*

```python
def download_usgs_3dep_selection(selection_file: str | Path, directory: str | Path) -> Path
```

Re-exported from: `particula.data.sources._usgs_collection`

Resume a selection or reproduce the pinned bytes of a full manifest.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_collection.py#L132-L189)

## particula.data.sources.download_worldcover

*function*

```python
def download_worldcover(tile: WorldCoverTile, directory: str | Path, *, expected_sha256: str | None = None) -> Path
```

Re-exported from: `particula.data.sources.worldcover`

Download an original classification GeoTIFF with its provenance receipt.

**Parameters**

- `tile` (`WorldCoverTile`) — Entry from a current search or a saved WorldCover selection.
- `directory` (`str | Path`) — Destination for the original archive filename.
- `expected_sha256` (`str | None`) (default: `None`) — Optional 64-digit hexadecimal SHA-256 from a previous receipt. A mismatch is rejected before replacing a local file.

**Returns**

- (`Path`) — Path to the original GeoTIFF, with native grid, mask and class codes.

**Raises**

- `ImportError` — Install the terrain extra for GeoTIFF validation.
- `ValueError` — Invalid digest, unexpected grid or edition metadata.
- `DownloadError` — The selected object changed or the transfer failed.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L199-L252)

## particula.data.sources.download_zenodo_files

*function*

```python
def download_zenodo_files(identifier: str | int, filenames: Sequence[str], directory: str | Path) -> list[Path]
```

Re-exported from: `particula.data.sources.zenodo`

Retrieve named files from one pinned Zenodo version into directory/ID.

**Parameters**

- `identifier` (`str | int`) — Numeric version ID or Zenodo version DOI. Use the record_id from preview_zenodo after discovering a concept DOI.
- `filenames` (`Sequence[str]`) — Nonempty sequence of distinct, exact archive filenames.
- `directory` (`str | Path`) — Destination root. Files retain their original names in a subdirectory named for the numeric version ID.

**Returns**

- (`list[Path]`) — Paths in the requested order. Each file has a SHA-256 receipt in
- (`list[Path]`) — the adjacent `.particula-provenance/` directory for verify_download.

**Raises**

- `ValueError` — The record is invalid, the identifier selects a concept,
or a filename is missing, repeated, unavailable or aliases
another filename on the destination filesystem.
- `DownloadError` — A request failed or the bytes differ from the
advertised size or MD5. Earlier verified files remain on disk
if a later transfer fails. Retry using the same version ID.
- `OSError` — A local file or receipt could not be written.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L174-L239)

## particula.data.sources.list_arm_files

*function*

```python
def list_arm_files(datastream: str, start: str, end: str) -> list[str]
```

Re-exported from: `particula.data.sources.providers`

List ARM Live filenames for a datastream and provider date range.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L30-L39)

## particula.data.sources.list_e3sm_inputs

*function*

```python
def list_e3sm_inputs() -> dict
```

Re-exported from: `particula.data.sources.e3sm`

Read the packaged CASS and SPA fixture manifest offline.

**Returns**

- (`dict`) — Collection metadata and the 16 original files in fixture order.
- (`dict`) — Each entry gives the inputdata-relative path, HTTPS source URL, role,
- (`dict`) — applicable configurations, byte count and SHA-256. The upstream
- (`dict`) — revision identifies the E3SM configuration that uses these inputs.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/e3sm.py#L11-L21)

## particula.data.sources.login

*function*

```python
def login(provider: str, *, token: str | None = None, username: str | None = None, offline: bool = False) -> None
```

Re-exported from: `particula.data.sources.auth`

Save a provider token in the OS credential store.

Set ``offline=True`` for an EarthCARE MAAP offline token. Particula
checks it with ESA before replacing the saved credential and exchanges
it for a fresh access token at download time. Other logins store access
tokens directly.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L120-L171)

## particula.data.sources.logout

*function*

```python
def logout(provider: str) -> None
```

Re-exported from: `particula.data.sources.auth`

Remove this provider's saved credential from the current OS account.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/auth.py#L174-L183)

## particula.data.sources.preview_hrrr

*function*

```python
def preview_hrrr(cycle: str | datetime, lead: int, variable: str, level: str, *, domain: str = 'conus', product: str = 'wrfsfc') -> HrrrMessage
```

Re-exported from: `particula.data.sources.hrrr`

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

## particula.data.sources.preview_pangaea

*function*

```python
def preview_pangaea(doi: str, *, filename: str | None = None) -> PangaeaRecord
```

Re-exported from: `particula.data.sources.pangaea`

Resolve a dataset DOI and list its children or downloadable originals.

**Parameters**

- `doi` (`str`) — PANGAEA DOI, optionally prefixed by doi: or a DOI resolver URL.
- `filename` (`str | None`) (default: `None`) — Optional exact original name. Request its headers to preview the advertised byte count and checksum without fetching the body.

**Returns**

- (`PangaeaRecord`) — Citation and access conditions plus exact selectable filenames.
- (`PangaeaRecord`) — A series lists child DOIs. A file inventory lists the table and
- (`PangaeaRecord`) — hosted download links published in its HTML data matrix.

**Raises**

- `ValueError` — Invalid DOI or inconsistent dataset metadata.
- `DownloadError` — The archive request failed or returned invalid XML.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/pangaea.py#L198-L248)

## particula.data.sources.preview_zenodo

*function*

```python
def preview_zenodo(identifier: str | int) -> ZenodoRecord
```

Re-exported from: `particula.data.sources.zenodo`

Resolve a record ID or Zenodo DOI and list files without downloading.

**Parameters**

- `identifier` (`str | int`) — Positive numeric record ID or Zenodo DOI of the form `10.5281/zenodo.N`. A DOI may include a `doi:` prefix or a `https://doi.org/` prefix. A concept DOI selects the current published version at the time of the request.

**Returns**

- (`ZenodoRecord`) — A version-specific record with attribution, license and file metadata.
- (`ZenodoRecord`) — Save its record_id and selected filenames for repeatable retrieval.

**Raises**

- `ValueError` — The identifier is invalid or the provider returned
inconsistent or incomplete record metadata.
- `DownloadError` — The archive request failed or yielded invalid JSON.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/zenodo.py#L91-L130)

## particula.data.sources.read_aeronet

*function*

```python
def read_aeronet(path: str | Path) -> Iterator[AeronetRow]
```

Re-exported from: `particula.data.sources.aeronet`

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

## particula.data.sources.read_earthcare_profiles

*function*

```python
def read_earthcare_profiles(pair: EarthcarePair, directory: str | Path, *, resolution: str = 'high', filenames: tuple[str, str] | None = None) -> EarthcareProfiles
```

Re-exported from: `particula.data.sources._earthcare_profiles`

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

## particula.data.sources.read_ebas_spectrum

*function*

```python
def read_ebas_spectrum(path: str | Path, at: str | datetime) -> EbasSpectrum
```

Re-exported from: `particula.data.sources._ebas_spectrum`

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

## particula.data.sources.save_usgs_3dep_selection

*function*

```python
def save_usgs_3dep_selection(tiles: list[TerrainTile], target: str | Path, *, bbox) -> Path
```

Re-exported from: `particula.data.sources._usgs_collection`

Save a versioned preview and its original west/south/east/north box.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/_usgs_collection.py#L66-L72)

## particula.data.sources.search_earthcare

*function*

```python
def search_earthcare(start: str | datetime, end: str | datetime, *, bbox: Sequence[float]) -> list[EarthcarePair]
```

Re-exported from: `particula.data.sources.earthcare`

Discover validated ATLID pairs intersecting a region and time interval.

**Parameters**

- `start` (`str | datetime`) — Inclusive timezone-aware instant or ISO timestamp.
- `end` (`str | datetime`) — Exclusive timezone-aware instant or ISO timestamp.
- `bbox` (`Sequence[float]`) — West, south, east, north in degrees. Split at the dateline.

**Returns**

- (`list[EarthcarePair]`) — Complete pairs ordered by sensing time, orbit, frame and baseline.
- (`list[EarthcarePair]`) — A single product or a baseline mismatch cannot form a pair. Catalog
- (`list[EarthcarePair]`) — footprints select frames. The reader filters individual profiles.

**Raises**

- `ValueError` — Invalid interval, bounds or inconsistent product metadata.
- `DownloadError` — Incomplete response or ambiguous processing revisions.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/earthcare.py#L175-L256)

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

## particula.data.sources.search_ebas

*function*

```python
def search_ebas(start: str | datetime, end: str | datetime, *, facility: str = '9cxe', instrument: str = 'NILU_DMPSmodel2_BIR') -> list[EbasRecord]
```

Re-exported from: `particula.data.sources.ebas`

Discover archived mobility-size files overlapping a half-open interval.

**Parameters**

- `start` (`str | datetime`) — Inclusive timezone-aware start instant.
- `end` (`str | datetime`) — Exclusive timezone-aware end instant.
- `facility` (`str`) (default: `'9cxe'`) — ACTRIS facility code. The qualified pilot is Birkenes II.
- `instrument` (`str`) (default: `'NILU_DMPSmodel2_BIR'`) — Exact EBAS mobility instrument name at the chosen facility.

**Returns**

- (`list[EbasRecord]`) — DOI-sorted records with public original assets and overlapping
- (`list[EbasRecord]`) — instrument coverage. An empty list means no matching catalog records.
- (`list[EbasRecord]`) — The downloader verifies Level 2 and the instrument against the file.

**Raises**

- `ValueError` — Invalid interval, facility or instrument.
- `DownloadError` — Incomplete catalog response or pagination failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/ebas.py#L113-L185)

## particula.data.sources.search_nexrad

*function*

```python
def search_nexrad(station: str, start: str | datetime, end: str | datetime) -> list[NexradVolume]
```

Re-exported from: `particula.data.sources.nexrad`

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

## particula.data.sources.search_usgs_3dep

*function*

```python
def search_usgs_3dep(bbox, resolution_arcsec: int = 1) -> list[TerrainTile]
```

Re-exported from: `particula.data.sources.usgs_3dep`

Preview current tiles for west, south, east, north in decimal degrees.

No credentials or file transfers are needed. Each record identifies a
dated edition. Provider-reported sizes may be unknown.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/usgs_3dep.py#L134-L162)

## particula.data.sources.search_worldcover

*function*

```python
def search_worldcover(bounding_box: Sequence[float], *, year: int = 2021, version: str = 'v200') -> list[WorldCoverTile]
```

Re-exported from: `particula.data.sources.worldcover`

List published Map tiles overlapping a WGS84 rectangle.

**Parameters**

- `bounding_box` (`Sequence[float]`) — West, south, east and north in degrees. Split regions crossing the antimeridian into two requests.
- `year` (`int`) (default: `2021`) — Observation year, currently 2021.
- `version` (`str`) (default: `'v200'`) — Classification algorithm edition, currently v200.

**Returns**

- (`list[WorldCoverTile]`) — Tiles sorted by identifier. Edge-only contact is excluded. An area
- (`list[WorldCoverTile]`) — without published tiles returns an empty list.

**Raises**

- `ValueError` — Invalid box, edition or object metadata.
- `DownloadError` — The public S3 listing is unavailable or incomplete.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/worldcover.py#L89-L138)

## particula.data.sources.submit_copernicus

*function*

```python
def submit_copernicus(collection: str, inputs: dict) -> str
```

Re-exported from: `particula.data.sources.providers`

Submit one ADS selection and return its resumable job identifier.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/providers.py#L237-L246)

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

## particula.data.sources.verify_e3sm_inputs

*function*

```python
def verify_e3sm_inputs(directory: str | Path) -> list[Path]
```

Re-exported from: `particula.data.sources.e3sm`

Rehash the complete cache against the packaged manifest offline.

**Parameters**

- `directory` (`str | Path`) — E3SM inputdata root containing the original atm/ tree. Caches staged by an existing model build can be checked directly.

**Returns**

- (`list[Path]`) — Paths of all verified originals in manifest order.

**Raises**

- `FileNotFoundError` — A required original is missing.
- `ValueError` — An original differs from the pinned SHA-256.

[View source](https://github.com/uncscode/particula/blob/main/particula/data/sources/e3sm.py#L30-L49)

**Modules**

- `particula.data.sources.__main__`
- `particula.data.sources._earthcare_profiles`
- `particula.data.sources._ebas_spectrum`
- `particula.data.sources._http`
- `particula.data.sources._maap`
- `particula.data.sources._s3`
- `particula.data.sources._usgs_collection`
- `particula.data.sources._usgs_transfer`
- `particula.data.sources.aeronet`
- `particula.data.sources.arm_met`
- `particula.data.sources.auth`
- `particula.data.sources.e3sm`
- `particula.data.sources.earthcare`
- `particula.data.sources.earthdata`
- `particula.data.sources.earthdata_catalog`
- `particula.data.sources.ebas`
- `particula.data.sources.hrrr`
- `particula.data.sources.nexrad`
- `particula.data.sources.pangaea`
- `particula.data.sources.provenance`
- `particula.data.sources.providers`
- `particula.data.sources.usgs_3dep`
- `particula.data.sources.usgs_terrain`
- `particula.data.sources.worldcover`
- `particula.data.sources.zenodo`
