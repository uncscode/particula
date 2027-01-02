# particula.experiments.paired

*module*

Review, admit and recover two dry chamber cases in one local store.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L1-L1)

## particula.experiments.paired._CASE

*attribute* · *module attribute*

```python
_CASE = {'slot_pair_steps': 54000000, 'wall_slot_steps': 360000, 'total_substeps': 4800, 'output_bytes': 1000000, 'walltime_s': 120}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L29-L35)

## particula.experiments.paired._MASS_LIMIT

*attribute* · *module attribute*

```python
_MASS_LIMIT = 0.00013
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L43-L43)

## particula.experiments.paired._TOTAL

*attribute* · *module attribute*

```python
_TOTAL = {'slot_pair_steps': 97200000, 'wall_slot_steps': 648000, 'total_substeps': 8640, 'output_bytes': 1800000, 'walltime_s': 240}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L36-L42)

## particula.experiments.paired._WARNINGS

*attribute* · *module attribute*

```python
_WARNINGS = ['Illustrative dry spheres. Check grid, tails, step and process order for convergence before scientific use.', 'Admission checks resources only. Dense populations can fail or lose accuracy. CPU and memory are advisory. Numeric bytes exclude overhead.', The exclusive {_MASS_LIMIT} mass residual limit is calibrated on the six-hour example. Other inputs can fail even when runnable. Check grid and time-step refinement before interpreting results., 'The airborne gap includes altered coagulation. Use cumulative deposition for wall removal per air volume.']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L44-L55)

## particula.experiments.paired.PairedResults

*class* · *dataclass*

```python
class PairedResults
```

Access verified histories by name, including after partial execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L381-L426)

### particula.experiments.paired.PairedResults._summary

*attribute* · *instance attribute*

```python
_summary: dict
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L387-L387)

### particula.experiments.paired.PairedResults._verified

*attribute* · *instance attribute*

```python
_verified: dict[str, ExperimentResults]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L386-L386)

### particula.experiments.paired.PairedResults.plan

*attribute* · *instance attribute*

```python
plan: ExperimentPlan
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L385-L385)

### particula.experiments.paired.PairedResults.histories

*property*

```python
histories: dict[str, AnalysisResult]
```

Return the complete arrays and metadata for each verified case.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L390-L392)

### particula.experiments.paired.PairedResults.__init__

*method*

```python
def __init__(plan: ExperimentPlan, _verified: dict[str, ExperimentResults], _summary: dict) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L0-L0)

### particula.experiments.paired.PairedResults.save

*method*

```python
def save(directory: str | Path) -> Path
```

Reverify both cases and publish the replay script last.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L398-L426)

### particula.experiments.paired.PairedResults.summary

*method*

```python
def summary() -> dict
```

Report both outcomes and compare only complete verified histories.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L394-L396)

## particula.experiments.paired._budget

*function*

```python
def _budget(cases: dict) -> tuple[dict, bool]
```

Count work even on sparse schedules and sum foreground deadlines.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L58-L72)

## particula.experiments.paired._case_dir

*function*

```python
def _case_dir(root: Path, name: str) -> Path
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L75-L76)

## particula.experiments.paired._checked

*function*

```python
def _checked(path: Path, expected: str) -> bytes
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L154-L158)

## particula.experiments.paired._inputs

*function*

```python
def _inputs(root: Path, review: dict) -> dict[str, bytes]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L161-L175)

## particula.experiments.paired._metrics

*function*

```python
def _metrics(result: ExperimentResults, case: dict, name: str) -> dict
```

Check both bin sums and the signed residual at every saved time.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L221-L298)

## particula.experiments.paired.inspect_pair

*function*

```python
def inspect_pair(plan: ExperimentPlan, review: dict) -> PairedResults
```

Look up both IDs even if the first case failed or has no reservation.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L301-L378)

## particula.experiments.paired.prepare_pair

*function*

```python
def prepare_pair(experiment: Experiment, state: Aerosol, recipes: dict, assumptions: dict) -> ExperimentPlan
```

Pin both local approvals before admitting either job.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L79-L151)

## particula.experiments.paired.submit_pair

*function*

```python
def submit_pair(plan: ExperimentPlan, review: dict) -> PairedResults
```

Claim once, then stop on the first uncertain or unverified outcome.

[View source](https://github.com/uncscode/particula/blob/main/particula/experiments/paired.py#L178-L218)
