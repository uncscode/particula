# particula.execution._nucleation_saturation

*module*

Resolve saturation ownership for native nucleation cycles.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_nucleation_saturation.py#L1-L1)

## particula.execution._nucleation_saturation._gated_source

*function*

```python
def _gated_source(process)
```

Return whether this leaf reads precursor saturation.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_nucleation_saturation.py#L18-L24)

## particula.execution._nucleation_saturation._precursor_pressures

*function*

```python
def _precursor_pressures(vapor, gas, box, temperature, lanes)
```

Give pressure callbacks detached inputs for just the current box.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_nucleation_saturation.py#L53-L75)

## particula.execution._nucleation_saturation._saturation_update

*function*

```python
def _saturation_update(state, binding, process)
```

Validate original storage and compute all boxes before writing.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_nucleation_saturation.py#L78-L121)

## particula.execution._nucleation_saturation.execute_sequence_leaf

*function*

```python
def execute_sequence_leaf(state, binding, process, interval, **options)
```

Include the in-place refresh in a plain sequence's source transaction.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_nucleation_saturation.py#L131-L160)

## particula.execution._nucleation_saturation.nucleation_provider

*function*

```python
def nucleation_provider(processes, *, prepared=False)
```

Bind one full-gas vapor law to the precursor lanes read in this cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_nucleation_saturation.py#L27-L50)

## particula.execution._nucleation_saturation.refresh_saturation

*function*

```python
def refresh_saturation(state, binding, process=None)
```

Update a detached candidate or publish a completed cycle's ratios.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_nucleation_saturation.py#L124-L128)
