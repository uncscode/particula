# particula.dynamics.chemistry.catalog.corrections

*module*

Match proposed Particula product edits against pinned York MCM evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L1-L1)

## particula.dynamics.chemistry.catalog.corrections.ASSET

*attribute* · *module attribute*

```python
ASSET = 'mcm_corrections.json'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L14-L14)

## particula.dynamics.chemistry.catalog.corrections.FORMAT

*attribute* · *module attribute*

```python
FORMAT = 'particula.mcm-correction-selection/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L13-L13)

## particula.dynamics.chemistry.catalog.corrections.SHA256

*attribute* · *module attribute*

```python
SHA256 = '7dfd3b6c37ad902ba0d060e2649f0037efc6b0075422d189c37f1368b5314784'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L15-L15)

## particula.dynamics.chemistry.catalog.corrections._database

*function* · *cached*

```python
def _database()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L26-L28)

## particula.dynamics.chemistry.catalog.corrections._direct_issue

*function*

```python
def _direct_issue(record, manifest, edit)
```

Check complete York bytes, parsed evidence and local snapshot ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L93-L131)

## particula.dynamics.chemistry.catalog.corrections._file_issue

*function*

```python
def _file_issue(supplied, expected, mechanism)
```

Validate local filenames and the complete named recipe separately.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L55-L90)

## particula.dynamics.chemistry.catalog.corrections._issue

*function*

```python
def _issue(record, manifest, edit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L134-L144)

## particula.dynamics.chemistry.catalog.corrections._match

*function*

```python
def _match(record)
```

Allow relabeled advisory matches, never activate from a label.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L41-L52)

## particula.dynamics.chemistry.catalog.corrections._oxygen

*function*

```python
def _oxygen(edit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L164-L177)

## particula.dynamics.chemistry.catalog.corrections._selection

*function*

```python
def _selection(lock, identifier)
```

Compile a detached product change, then add any material-only O2.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L180-L228)

## particula.dynamics.chemistry.catalog.corrections.database_bytes

*function*

```python
def database_bytes()
```

Read the same checked sidecar in a source checkout and a wheel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L18-L23)

## particula.dynamics.chemistry.catalog.corrections.discovery

*function*

```python
def discovery(record, manifest)
```

Describe an alternative and report any missing application evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L147-L161)

## particula.dynamics.chemistry.catalog.corrections.locked_correction

*function*

```python
def locked_correction(lock)
```

Rebuild every field on replay, even after checksum regeneration.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L236-L252)

## particula.dynamics.chemistry.catalog.corrections.select

*function*

```python
def select(lock, identifier)
```

Pin one explicit hypothesis with its effective native channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L231-L233)

## particula.dynamics.chemistry.catalog.corrections.uptake_prefixes

*function* · *cached*

```python
def uptake_prefixes() -> tuple[str, ...]
```

Guard oxygen uptake even for a detached ID from an older digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L31-L38)
