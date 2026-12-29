# particula.dynamics.chemistry.catalog.requirements

*module*

Build a detached, read-only requirements report for a catalog selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L1-L1)

## particula.dynamics.chemistry.catalog.requirements.FORMAT

*attribute* · *module attribute*

```python
FORMAT = 'particula.chemical-requirements/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L61-L61)

## particula.dynamics.chemistry.catalog.requirements.GUIDANCE

*attribute* · *module attribute*

```python
GUIDANCE = {: FAMILY_INPUTS, 'proposed_correction': 'Unconfirmed Particula hypothesis. Supply the effective native species and review the species assignment and any O2 term.', 'reviewed_reservoir': 'Supply the declared gas column. Choose evolving, constant prescribed or time-series ownership in GasChemistry.', 'SOAP': "Map precursors and oxidants to the declared yield bins. Check each table's unit evidence, NOx endpoints and density scaling.", 'aging': "Map source and target gas bins. Verify OH exposure and the aging coefficient against each host's unit evidence."}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L65-L83)

## particula.dynamics.chemistry.catalog.requirements._alternative_snapshots

*function*

```python
def _alternative_snapshots(pools, schemes)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L738-L748)

## particula.dynamics.chemistry.catalog.requirements._assembly_issues

*function*

```python
def _assembly_issues(report, binding)
```

Explain joint denials while preserving single-law export for review.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L765-L815)

## particula.dynamics.chemistry.catalog.requirements._bin_blockers

*function*

```python
def _bin_blockers(meta)
```

Distinguish precursor tables from aging transfers and molecular sides.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L224-L250)

## particula.dynamics.chemistry.catalog.requirements._binary_parts

*function*

```python
def _binary_parts(value)
```

Split a positive integer or float into odd part times 2**exponent.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L614-L618)

## particula.dynamics.chemistry.catalog.requirements._blockers

*function*

```python
def _blockers(row)
```

Keep unresolved work distinct from raw flags and the first denial.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L276-L328)

## particula.dynamics.chemistry.catalog.requirements._branch_rates

*function*

```python
def _branch_rates(row, order)
```

Compare native laws and corroborated molecular laws independently.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L661-L690)

## particula.dynamics.chemistry.catalog.requirements._channel

*function*

```python
def _channel(record, manifest, close_oxygen)
```

Inspect the source before considering any reviewed gas term.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L441-L507)

## particula.dynamics.chemistry.catalog.requirements._check_native

*function*

```python
def _check_native(record, manifest)
```

Keep the source reaction ID in the native parser's diagnostic.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L176-L200)

## particula.dynamics.chemistry.catalog.requirements._check_photolysis_link

*function*

```python
def _check_photolysis_link(record, manifest, selected)
```

Check the header link even when the primary row was not selected.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L86-L114)

## particula.dynamics.chemistry.catalog.requirements._check_record

*function*

```python
def _check_record(record, snapshots, selected)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L151-L173)

## particula.dynamics.chemistry.catalog.requirements._check_selection

*function*

```python
def _check_selection(lock)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L203-L221)

## particula.dynamics.chemistry.catalog.requirements._check_source

*function*

```python
def _check_source(record)
```

Validate the source fields used to construct and inspect a channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L132-L148)

## particula.dynamics.chemistry.catalog.requirements._check_source_rate

*function*

```python
def _check_source_rate(record)
```

Validate rate fields when conversion relies on the source.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L117-L129)

## particula.dynamics.chemistry.catalog.requirements._conflicts

*function*

```python
def _conflicts(channels, inputs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L818-L848)

## particula.dynamics.chemistry.catalog.requirements._host_routine

*function*

```python
def _host_routine(record, digest)
```

Cite conditional chemUCI dependencies separately from the source deck.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L331-L374)

## particula.dynamics.chemistry.catalog.requirements._material_only

*function*

```python
def _material_only(record, manifest)
```

Require a usable source law independent of the missing gas term.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L517-L537)

## particula.dynamics.chemistry.catalog.requirements._network_issue

*function*

```python
def _network_issue(lock, channels)
```

Check assembly and describe only validated material corrections.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L851-L900)

## particula.dynamics.chemistry.catalog.requirements._operator_blockers

*function*

```python
def _operator_blockers(row)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L253-L273)

## particula.dynamics.chemistry.catalog.requirements._photolysis

*function*

```python
def _photolysis(record, issue, routine, native)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L377-L399)

## particula.dynamics.chemistry.catalog.requirements._prefactor_key

*function*

```python
def _prefactor_key(a, b, reference)
```

Compare A / T_ref**b exactly for a common exponent b = p/q.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L621-L635)

## particula.dynamics.chemistry.catalog.requirements._rate_key

*function*

```python
def _rate_key(rate)
```

Compare solver laws, allowing equivalent parameterizations.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L648-L658)

## particula.dynamics.chemistry.catalog.requirements._repeated_branches

*function*

```python
def _repeated_branches(channels)
```

Report a repeated group once even if both comparisons detect it.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L693-L711)

## particula.dynamics.chemistry.catalog.requirements._requires_external_input

*function*

```python
def _requires_external_input(quantity, provider, status)
```

Identify inputs that a standalone native gas law cannot supply.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L510-L514)

## particula.dynamics.chemistry.catalog.requirements._signature

*function*

```python
def _signature(row)
```

Screen matching sides, including unsupported and aliased pathways.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L540-L567)

## particula.dynamics.chemistry.catalog.requirements._signatures

*function*

```python
def _signatures(row)
```

Index declared slots and active products separately for SOAP.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L570-L584)

## particula.dynamics.chemistry.catalog.requirements._solver_rate

*function*

```python
def _solver_rate(rate)
```

Represent each validated native field at Reaction.parse precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L638-L645)

## particula.dynamics.chemistry.catalog.requirements._source_conflicts

*function*

```python
def _source_conflicts(channels, snapshots)
```

Group by specific source claims, never by formula or label alone.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L714-L735)

## particula.dynamics.chemistry.catalog.requirements._source_dependencies

*function*

```python
def _source_dependencies(row, manifest)
```

Interpret deck, heterogeneous and bin evidence on the detached row.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L402-L438)

## particula.dynamics.chemistry.catalog.requirements._variants

*function*

```python
def _variants(channels, inputs)
```

Index candidates once. Preserve all owners even after a rejection.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L587-L611)

## particula.dynamics.chemistry.catalog.requirements.assembly_error

*function*

```python
def assembly_error(report, *, binding)
```

Retain the original error field for an isolated input failure.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L751-L762)

## particula.dynamics.chemistry.catalog.requirements.report

*function*

```python
def report(lock)
```

Describe input needs without binding state or evaluating rates.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/requirements.py#L903-L1010)
