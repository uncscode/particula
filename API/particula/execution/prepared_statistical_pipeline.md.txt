# particula.execution.prepared_statistical_pipeline

*module*

Prepare and resume fixed-capacity statistical split cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L1-L1)

## particula.execution.prepared_statistical_pipeline._NODE_TYPES

*attribute* · *module attribute*

```python
_NODE_TYPES = (MassCondensation, StatisticalChemistry, GasChemistry)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L29-L29)

## particula.execution.prepared_statistical_pipeline._attach

*function*

```python
def _attach(owner, state, processes, coupling, arrays, signature)
```

Install event stages in caller order before capture or execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L110-L156)

## particula.execution.prepared_statistical_pipeline._check_controls

*function*

```python
def _check_controls(selected, state, coupling)
```

Validate fixed solver, forcing and bounded device work controls.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L32-L70)

## particula.execution.prepared_statistical_pipeline._plan

*function*

```python
def _plan(processes, state, coupling, dt)
```

Admit exact native leaves and one occurrence of each process family.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L73-L107)

## particula.execution.prepared_statistical_pipeline._validate_labels

*function*

```python
def _validate_labels(particles, nodes, labels, slots, next_origin)
```

Reject invalid origins or different charges on a single live flank.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L270-L310)

## particula.execution.prepared_statistical_pipeline._validate_subgroups

*function*

```python
def _validate_subgroups(packets, index, slots, row, group, charge, origins)
```

Check local and transferred flanks against their fitted donors.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L313-L332)

## particula.execution.prepared_statistical_pipeline.prepare_pipeline

*function*

```python
def prepare_pipeline(processes, aerosol, device, dt, time, seed, logical_ids, reduction, coupling, capacity)
```

Prepare shared endpoint state once, including dormant event slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L159-L212)

## particula.execution.prepared_statistical_pipeline.resume_pipeline

*function*

```python
def resume_pipeline(processes, saved, backend, device)
```

Restore canonical primaries and event counters on the exact device.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L335-L354)

## particula.execution.prepared_statistical_pipeline.validate_pipeline

*function*

```python
def validate_pipeline(saved)
```

Validate metadata against authoritative resident bytes before upload.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/prepared_statistical_pipeline.py#L215-L267)
