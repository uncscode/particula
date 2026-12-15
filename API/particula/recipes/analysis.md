# particula.recipes.analysis

*module*

Registered number histograms from immutable discrete simulation archives.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L1-L1)

## particula.recipes.analysis._MAX_BYTES

*attribute* · *module attribute*

```python
_MAX_BYTES = 128 * 1024 ** 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L28-L28)

## particula.recipes.analysis._REQUIRED

*attribute* · *module attribute*

```python
_REQUIRED = ('particle_population', 'particle_masses', 'volume')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L27-L27)

## particula.recipes.analysis.SizeHistogram

*class* · *dataclass*

```python
class SizeHistogram
```

Integrated number density per radius interval for one box and time.

**Attributes**

- `sha256` (`str`) — Digest of the normalized analysis request, including parent.
- `parent_sha256` (`str`) — Digest of the exact source archive bytes.
- `time_row` (`int`) — Zero-based index into the parent time axis.
- `time_s` (`float`) — Recorded physical time in seconds.
- `radius_edges_m` (`tuple[float, ...]`) — Increasing edges in metres, length N + 1.
- `number_density_m3` (`tuple[float, ...]`) — N bin totals in m⁻³ of air. Intervals include their left edge. Only the last includes its right edge.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L31-L50)

### particula.recipes.analysis.SizeHistogram.number_density_m3

*attribute* · *instance attribute*

```python
number_density_m3: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L50-L50)

### particula.recipes.analysis.SizeHistogram.parent_sha256

*attribute* · *instance attribute*

```python
parent_sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L46-L46)

### particula.recipes.analysis.SizeHistogram.radius_edges_m

*attribute* · *instance attribute*

```python
radius_edges_m: tuple[float, ...]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L49-L49)

### particula.recipes.analysis.SizeHistogram.sha256

*attribute* · *instance attribute*

```python
sha256: str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L45-L45)

### particula.recipes.analysis.SizeHistogram.time_row

*attribute* · *instance attribute*

```python
time_row: int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L47-L47)

### particula.recipes.analysis.SizeHistogram.time_s

*attribute* · *instance attribute*

```python
time_s: float
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L48-L48)

### particula.recipes.analysis.SizeHistogram.__init__

*method*

```python
def __init__(sha256: str, parent_sha256: str, time_row: int, time_s: float, radius_edges_m: tuple[float, ...], number_density_m3: tuple[float, ...]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L0-L0)

## particula.recipes.analysis._check_parent

*function*

```python
def _check_parent(result: AnalysisResult)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L137-L180)

## particula.recipes.analysis._check_provenance

*function*

```python
def _check_provenance(metadata, arrays)
```

Reconcile the resolved simulation, its schedule and solver metadata.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L183-L246)

## particula.recipes.analysis._check_totals

*function*

```python
def _check_totals(arrays, row, weights)
```

Reject conflicting totals when the selected row also records them.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L249-L264)

## particula.recipes.analysis._histogram_inputs

*function*

```python
def _histogram_inputs(request, parent)
```

Validate the pinned archive and selected row before binning.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L267-L284)

## particula.recipes.analysis._parent

*function*

```python
def _parent(path, digest)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L103-L122)

## particula.recipes.analysis._positive_radii

*function*

```python
def _positive_radii(masses, density)
```

Require representable single-material radii using ParticleData order.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L125-L134)

## particula.recipes.analysis._request

*function*

```python
def _request(recipe)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L80-L100)

## particula.recipes.analysis.analysis_catalog

*function*

```python
def analysis_catalog() -> list[dict]
```

Describe offline analysis operations and required parent measurements.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L58-L77)

## particula.recipes.analysis.analysis_schema

*function*

```python
def analysis_schema() -> dict
```

Return a detached JSON Schema for registered v1 analysis requests.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L53-L55)

## particula.recipes.analysis.run_analysis

*function*

```python
def run_analysis(recipe: str | bytes, *, parent: str | Path) -> SizeHistogram
```

Bin raw counts divided by air volume without running a simulation.

**Parameters**

- `recipe` (`str | bytes`) — Analysis v1 JSON text or bytes up to 65,536 characters or bytes. Pin the complete archive SHA-256 and a zero-based row.
- `parent` (`str | Path`) — Single-material simulation archive, at most 128 MiB on disk and expanded. Only native v2 extensive discrete histories qualify. The selected row requires positive masses and radii in all bins. The initial grid and all Brownian grids require representable positive radii. Closed water histories require fixed counts per bin. A populated bin may reach zero mass only in the final recorded row, which still permits analysis of earlier wet rows. Depletion between observations can go undetected.

**Returns**

- (`SizeHistogram`) — Per-bin number density for spherical radii in the covered range.

**Raises**

- `ValueError` — For invalid requests, stale or incompatible parents,
missing histories or nonrepresentable radii or densities.
- `OSError` — If the parent cannot be read.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/analysis.py#L287-L330)
