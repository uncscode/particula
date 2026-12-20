# particula.dynamics.chemistry.catalog.requirements

*module*

Build a detached, read-only requirements report for a catalog selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L1-L1)

## particula.dynamics.chemistry.catalog.requirements.FORMAT

*attribute* · *module attribute*

```python
FORMAT = 'particula.chemical-requirements/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L27-L27)

## particula.dynamics.chemistry.catalog.requirements.GUIDANCE

*attribute* · *module attribute*

```python
GUIDANCE = {: FAMILY_INPUTS, 'SOAP': "Map precursors and oxidants to the declared yield bins. Check each table's unit evidence, NOx endpoints and density scaling.", 'aging': "Map source and target gas bins. Verify OH exposure and the aging coefficient against each host's unit evidence."}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L31-L41)

## particula.dynamics.chemistry.catalog.requirements._bin_blockers

*function*

```python
def _bin_blockers(meta)
```

Distinguish precursor tables from aging transfers and molecular sides.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L136-L162)

## particula.dynamics.chemistry.catalog.requirements._blockers

*function*

```python
def _blockers(row)
```

Keep unresolved work distinct from raw flags and the first denial.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L188-L238)

## particula.dynamics.chemistry.catalog.requirements._channel

*function*

```python
def _channel(record, manifest, close_oxygen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L351-L416)

## particula.dynamics.chemistry.catalog.requirements._check_photolysis_link

*function*

```python
def _check_photolysis_link(record, manifest, selected)
```

Check the header link even when the primary row was not selected.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L44-L73)

## particula.dynamics.chemistry.catalog.requirements._check_record

*function*

```python
def _check_record(record, snapshots, selected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L88-L115)

## particula.dynamics.chemistry.catalog.requirements._check_selection

*function*

```python
def _check_selection(lock)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L118-L133)

## particula.dynamics.chemistry.catalog.requirements._check_stoichiometry

*function*

```python
def _check_stoichiometry(record)
```

Validate both sides before any species-specific interpretation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L76-L85)

## particula.dynamics.chemistry.catalog.requirements._conflicts

*function*

```python
def _conflicts(channels, inputs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L493-L523)

## particula.dynamics.chemistry.catalog.requirements._host_routine

*function*

```python
def _host_routine(record, digest)
```

Cite conditional chemUCI dependencies separately from the source deck.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L241-L284)

## particula.dynamics.chemistry.catalog.requirements._operator_blockers

*function*

```python
def _operator_blockers(row)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L165-L185)

## particula.dynamics.chemistry.catalog.requirements._photolysis

*function*

```python
def _photolysis(record, issue, routine, native)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L287-L309)

## particula.dynamics.chemistry.catalog.requirements._signature

*function*

```python
def _signature(row)
```

Screen matching sides, including unsupported and aliased pathways.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L419-L446)

## particula.dynamics.chemistry.catalog.requirements._signatures

*function*

```python
def _signatures(row)
```

Index declared slots and active products separately for SOAP.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L449-L463)

## particula.dynamics.chemistry.catalog.requirements._source_dependencies

*function*

```python
def _source_dependencies(row, manifest)
```

Interpret deck, heterogeneous and bin evidence on the detached row.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L312-L348)

## particula.dynamics.chemistry.catalog.requirements._variants

*function*

```python
def _variants(channels, inputs)
```

Index candidates once. Preserve all owners even after a rejection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L466-L490)

## particula.dynamics.chemistry.catalog.requirements.report

*function*

```python
def report(lock)
```

Describe input needs without binding state or evaluating rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L526-L571)
