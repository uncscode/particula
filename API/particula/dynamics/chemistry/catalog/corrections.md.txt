# particula.dynamics.chemistry.catalog.corrections

*module*

Match Particula product and identity hypotheses to York MCM records.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L1-L1)

## particula.dynamics.chemistry.catalog.corrections.ASSET

*attribute* · *module attribute*

```python
ASSET = 'mcm_corrections.json'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L15-L15)

## particula.dynamics.chemistry.catalog.corrections.FORMAT

*attribute* · *module attribute*

```python
FORMAT = 'particula.mcm-correction-selection/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L14-L14)

## particula.dynamics.chemistry.catalog.corrections.SHA256

*attribute* · *module attribute*

```python
SHA256 = '7dfd3b6c37ad902ba0d060e2649f0037efc6b0075422d189c37f1368b5314784'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L16-L16)

## particula.dynamics.chemistry.catalog.corrections.SPECIES_ASSET

*attribute* · *module attribute*

```python
SPECIES_ASSET = 'mcm_species_corrections.json'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L18-L18)

## particula.dynamics.chemistry.catalog.corrections.SPECIES_SHA256

*attribute* · *module attribute*

```python
SPECIES_SHA256 = '07650d7c7b1a49d434e8f96c6adeac8870ea9cd9eb3ff0d119a9fa1a7ee46b98'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L19-L21)

## particula.dynamics.chemistry.catalog.corrections._database

*function* · *cached*

```python
def _database()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L43-L45)

## particula.dynamics.chemistry.catalog.corrections._direct_issue

*function*

```python
def _direct_issue(record, manifest, edit)
```

Check complete York bytes, parsed evidence and local snapshot ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L144-L182)

## particula.dynamics.chemistry.catalog.corrections._entries

*function* · *cached*

```python
def _entries()
```

Match formations and diagnostic losses by the same source fields.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L63-L89)

## particula.dynamics.chemistry.catalog.corrections._file_issue

*function*

```python
def _file_issue(supplied, expected, mechanism)
```

Validate local filenames and the complete named recipe separately.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L106-L141)

## particula.dynamics.chemistry.catalog.corrections._issue

*function*

```python
def _issue(record, manifest, edit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L185-L195)

## particula.dynamics.chemistry.catalog.corrections._match

*function*

```python
def _match(record)
```

Allow relabeled advisory matches, never activate from a label.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L92-L103)

## particula.dynamics.chemistry.catalog.corrections._oxygen

*function*

```python
def _oxygen(edit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L223-L236)

## particula.dynamics.chemistry.catalog.corrections._selection

*function*

```python
def _selection(lock, identifier)
```

Compile a detached product change, then add any material-only O2.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L239-L294)

## particula.dynamics.chemistry.catalog.corrections._species_database

*function* · *cached*

```python
def _species_database()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L58-L60)

## particula.dynamics.chemistry.catalog.corrections.database_bytes

*function*

```python
def database_bytes()
```

Read the same checked sidecar in a source checkout and a wheel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L24-L29)

## particula.dynamics.chemistry.catalog.corrections.discovery

*function*

```python
def discovery(record, manifest)
```

Describe an alternative and report any missing application evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L198-L220)

## particula.dynamics.chemistry.catalog.corrections.locked_correction

*function*

```python
def locked_correction(lock)
```

Rebuild every field on replay, even after checksum regeneration.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L302-L318)

## particula.dynamics.chemistry.catalog.corrections.select

*function*

```python
def select(lock, identifier)
```

Pin one explicit hypothesis with its effective native channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L297-L299)

## particula.dynamics.chemistry.catalog.corrections.species_bytes

*function*

```python
def species_bytes()
```

Pin the additional hypotheses to the original York source pins.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L32-L40)

## particula.dynamics.chemistry.catalog.corrections.uptake_prefixes

*function* · *cached*

```python
def uptake_prefixes() -> tuple[str, ...]
```

Guard oxygen uptake even for a detached ID from an older digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L48-L55)
