# particula.execution.prepared_statistical_pipeline

*module*

Prepare and resume fixed-capacity statistical split cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L1-L1)

## particula.execution.prepared_statistical_pipeline._NODE_TYPES

*attribute* · *module attribute*

```python
_NODE_TYPES = (MassCondensation, StatisticalChemistry, GasChemistry)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L34-L34)

## particula.execution.prepared_statistical_pipeline._attach

*function*

```python
def _attach(owner, state, processes, coupling, arrays, signature)
```

Install event stages in caller order before capture or execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L163-L208)

## particula.execution.prepared_statistical_pipeline._check_controls

*function*

```python
def _check_controls(selected, state, coupling)
```

Validate fixed solver, forcing and bounded device work controls.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L37-L75)

## particula.execution.prepared_statistical_pipeline._gated_precursor

*function*

```python
def _gated_precursor(selected)
```

Supply the event source's gate before the inner node plan refreshes.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L153-L160)

## particula.execution.prepared_statistical_pipeline._has_precursor_writer

*function*

```python
def _has_precursor_writer(processes, gas)
```

Check the single birth stage against its ordered predecessors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L99-L108)

## particula.execution.prepared_statistical_pipeline._plan

*function*

```python
def _plan(processes, state, coupling, dt, *, resuming=False)
```

Admit exact native leaves and one occurrence of each process family.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L111-L150)

## particula.execution.prepared_statistical_pipeline._validate_labels

*function*

```python
def _validate_labels(particles, nodes, labels, slots, next_origin)
```

Check endpoint counts, charges and origins against the fitted layout.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L323-L365)

## particula.execution.prepared_statistical_pipeline._validate_subgroups

*function*

```python
def _validate_subgroups(packets, index, slots, row, group, charge, origins)
```

Check local and transferred flanks against their fitted donors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L368-L387)

## particula.execution.prepared_statistical_pipeline._writes_precursor

*function*

```python
def _writes_precursor(process, gas, lane)
```

Exclude disabled reactions before deferring a device domain check.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L78-L96)

## particula.execution.prepared_statistical_pipeline.prepare_pipeline

*function*

```python
def prepare_pipeline(processes, aerosol, device, dt, time, seed, logical_ids, reduction, coupling, capacity)
```

Prepare shared endpoint state once, including dormant event slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L211-L265)

## particula.execution.prepared_statistical_pipeline.resume_pipeline

*function*

```python
def resume_pipeline(processes, saved, backend, device)
```

Restore canonical primaries and event counters on the exact device.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L390-L416)

## particula.execution.prepared_statistical_pipeline.validate_pipeline

*function*

```python
def validate_pipeline(saved)
```

Validate metadata against authoritative resident bytes before upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L268-L320)
