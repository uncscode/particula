# particula.dynamics.chemistry.catalog.requirements

*module*

Build a detached, read-only requirements report for a catalog selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L1-L1)

## particula.dynamics.chemistry.catalog.requirements.FORMAT

*attribute* · *module attribute*

```python
FORMAT = 'particula.chemical-requirements/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L36-L36)

## particula.dynamics.chemistry.catalog.requirements.GUIDANCE

*attribute* · *module attribute*

```python
GUIDANCE = {: FAMILY_INPUTS, 'SOAP': "Map precursors and oxidants to the declared yield bins. Check each table's unit evidence, NOx endpoints and density scaling.", 'aging': "Map source and target gas bins. Verify OH exposure and the aging coefficient against each host's unit evidence."}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L40-L50)

## particula.dynamics.chemistry.catalog.requirements._bin_blockers

*function*

```python
def _bin_blockers(meta)
```

Distinguish precursor tables from aging transfers and molecular sides.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L146-L172)

## particula.dynamics.chemistry.catalog.requirements._blockers

*function*

```python
def _blockers(row)
```

Keep unresolved work distinct from raw flags and the first denial.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L198-L248)

## particula.dynamics.chemistry.catalog.requirements._channel

*function*

```python
def _channel(record, manifest, close_oxygen)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L361-L426)

## particula.dynamics.chemistry.catalog.requirements._check_photolysis_link

*function*

```python
def _check_photolysis_link(record, manifest, selected)
```

Check the header link even when the primary row was not selected.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L53-L82)

## particula.dynamics.chemistry.catalog.requirements._check_record

*function*

```python
def _check_record(record, snapshots, selected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L97-L125)

## particula.dynamics.chemistry.catalog.requirements._check_selection

*function*

```python
def _check_selection(lock)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L128-L143)

## particula.dynamics.chemistry.catalog.requirements._check_stoichiometry

*function*

```python
def _check_stoichiometry(record)
```

Validate both sides before any species-specific interpretation.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L85-L94)

## particula.dynamics.chemistry.catalog.requirements._conflicts

*function*

```python
def _conflicts(channels, inputs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L503-L533)

## particula.dynamics.chemistry.catalog.requirements._host_routine

*function*

```python
def _host_routine(record, digest)
```

Cite conditional chemUCI dependencies separately from the source deck.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L251-L294)

## particula.dynamics.chemistry.catalog.requirements._operator_blockers

*function*

```python
def _operator_blockers(row)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L175-L195)

## particula.dynamics.chemistry.catalog.requirements._photolysis

*function*

```python
def _photolysis(record, issue, routine, native)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L297-L319)

## particula.dynamics.chemistry.catalog.requirements._signature

*function*

```python
def _signature(row)
```

Screen matching sides, including unsupported and aliased pathways.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L429-L456)

## particula.dynamics.chemistry.catalog.requirements._signatures

*function*

```python
def _signatures(row)
```

Index declared slots and active products separately for SOAP.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L459-L473)

## particula.dynamics.chemistry.catalog.requirements._source_dependencies

*function*

```python
def _source_dependencies(row, manifest)
```

Interpret deck, heterogeneous and bin evidence on the detached row.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L322-L358)

## particula.dynamics.chemistry.catalog.requirements._variants

*function*

```python
def _variants(channels, inputs)
```

Index candidates once. Preserve all owners even after a rejection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L476-L500)

## particula.dynamics.chemistry.catalog.requirements.report

*function*

```python
def report(lock)
```

Describe input needs without binding state or evaluating rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L536-L627)
