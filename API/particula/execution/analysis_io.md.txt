# particula.execution.analysis_io

*module*

Portable analysis results with explicit scientific and numerical provenance.

ZIP/NPY with a JSON manifest retains exact numeric dtypes and arbitrary named
axes without a new runtime dependency. HDF5/Zarr offer partial/chunked access
but require additional libraries and more complex atomic multi-object writes.
This bounded single-file format suits selected histories; it is not a streaming
store for unlimited particle snapshots, nor an exact-restart format.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L1-L1)

## particula.execution.analysis_io._WALL_OBSERVABLES

*attribute* · *module attribute*

```python
_WALL_OBSERVABLES = {'deposited_number_density': ('m^-3', ('box')), 'deposited_mass_density': ('kg m^-3', ('box', 'material')), 'mass_closure_residual': ('kg m^-3', ('box', 'material'))}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L21-L25)

## particula.execution.analysis_io.AnalysisResult

*class* · *dataclass*

```python
class AnalysisResult
```

Own loaded numeric observations and JSON scientific provenance.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L28-L33)

### particula.execution.analysis_io.AnalysisResult.arrays

*attribute* · *instance attribute*

```python
arrays: dict[str, np.ndarray]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L33-L33)

### particula.execution.analysis_io.AnalysisResult.metadata

*attribute* · *instance attribute*

```python
metadata: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L32-L32)

### particula.execution.analysis_io.AnalysisResult.__init__

*method*

```python
def __init__(metadata: dict, arrays: dict[str, np.ndarray]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L0-L0)

## particula.execution.analysis_io.AnalysisWriter

*class*

```python
class AnalysisWriter
```

Compose accepted recording with atomic replacement of an analysis file.

Each new output saves the bounded history so far. A write failure leaves
accepted physics and the new in-memory row intact; the prior file remains
usable. flush() retries that row without advancing physics or duplicating
history. File writing is a host observation action, outside CUDA capture.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L36-L88)

### particula.execution.analysis_io.AnalysisWriter._options

*attribute* · *instance attribute*

```python
_options = deepcopy(dict(configuration=configuration, numerical_settings=numerical_settings, source_identity=source_identity, compressed=compressed))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L60-L67)

### particula.execution.analysis_io.AnalysisWriter._saved_time

*attribute* · *instance attribute*

```python
_saved_time = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L72-L72)

### particula.execution.analysis_io.AnalysisWriter.path

*attribute* · *instance attribute*

```python
path = Path(path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L59-L59)

### particula.execution.analysis_io.AnalysisWriter.recorder

*attribute* · *instance attribute*

```python
recorder = recorder
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L58-L58)

### particula.execution.analysis_io.AnalysisWriter.last_time

*property*

```python
last_time
```

Return the last recorded time, including an unsaved row.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L75-L77)

### particula.execution.analysis_io.AnalysisWriter.__init__

*method*

```python
def __init__(recorder, path, *, configuration, numerical_settings, source_identity, compressed=True)
```

Detach and validate provenance without creating an output file.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L45-L72)

### particula.execution.analysis_io.AnalysisWriter.flush

*method*

```python
def flush()
```

Save an unsaved row; successful repeats do not replace the file.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L84-L88)

### particula.execution.analysis_io.AnalysisWriter.record

*method*

```python
def record(time, state)
```

Record a complete accepted state and save its accumulated history.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L79-L82)

## particula.execution.analysis_io._check_airborne_bounds

*function*

```python
def _check_airborne_bounds(number, mass, masses, counts)
```

Require physical densities and check sparse totals against the grid.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L289-L311)

## particula.execution.analysis_io._validate

*function*

```python
def _validate(metadata, arrays)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L218-L249)

## particula.execution.analysis_io._validate_header

*function*

```python
def _validate_header(metadata)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L133-L147)

## particula.execution.analysis_io._validate_observables

*function*

```python
def _validate_observables(version, arrays, science, dimensions, measure_units)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L354-L383)

## particula.execution.analysis_io._validate_population_observations

*function*

```python
def _validate_population_observations(version, science, arrays)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L344-L351)

## particula.execution.analysis_io._validate_science

*function*

```python
def _validate_science(science)
```

Validate analysis axes and species order and return measure units.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L179-L215)

## particula.execution.analysis_io._validate_species

*function*

```python
def _validate_species(science, dimensions)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L416-L439)

## particula.execution.analysis_io._validate_statistical_metadata

*function*

```python
def _validate_statistical_metadata(science, dimensions)
```

Require ordered material and physical box IDs on bulk-only records.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L150-L176)

## particula.execution.analysis_io._validate_wall_airborne

*function*

```python
def _validate_wall_airborne(arrays)
```

Check bulk densities against each available discrete observation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L314-L341)

## particula.execution.analysis_io._validate_wall_history

*function*

```python
def _validate_wall_history(metadata, arrays)
```

Require a complete cumulative budget from a discrete chamber run.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L252-L286)

## particula.execution.analysis_io.load_analysis

*function*

```python
def load_analysis(path, *, max_bytes=128 * 1024 * 1024)
```

Load and validate analysis data without executable deserialization.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L386-L413)

## particula.execution.analysis_io.save_analysis

*function*

```python
def save_analysis(recorder, path, *, configuration, numerical_settings, source_identity, compressed=True)
```

Save observations atomically with reproducibility inputs.

configuration, numerical_settings and source_identity are JSON objects, not
executable process instances. The caller supplies physical assumptions,
parameters, process order, tolerances, source revision and input identities.
Time is seconds; the scientific metadata carries all other units and axes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/analysis_io.py#L91-L130)
