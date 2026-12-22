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

## particula.dynamics.chemistry.catalog.corrections.EPOXIDE_ASSET

*attribute* · *module attribute*

```python
EPOXIDE_ASSET = 'mcm_epoxide_corrections.json'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L30-L30)

## particula.dynamics.chemistry.catalog.corrections.EPOXIDE_SHA256

*attribute* · *module attribute*

```python
EPOXIDE_SHA256 = '49f6aa8a8b2b5568554051e392372371b659220004da53ea59ab9b86a2152e16'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L31-L33)

## particula.dynamics.chemistry.catalog.corrections.FORMAT

*attribute* · *module attribute*

```python
FORMAT = 'particula.mcm-correction-selection/1'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L14-L14)

## particula.dynamics.chemistry.catalog.corrections.NITROLACTONE_ASSET

*attribute* · *module attribute*

```python
NITROLACTONE_ASSET = 'mcm_nitrolactone_corrections.json'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L26-L26)

## particula.dynamics.chemistry.catalog.corrections.NITROLACTONE_SHA256

*attribute* · *module attribute*

```python
NITROLACTONE_SHA256 = '927f5043acc897b1432a5ce789bd187672a88f63f1dac0857c65a91d35ddefb6'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L27-L29)

## particula.dynamics.chemistry.catalog.corrections.PERACID_ASSET

*attribute* · *module attribute*

```python
PERACID_ASSET = 'mcm_peracid_corrections.json'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L22-L22)

## particula.dynamics.chemistry.catalog.corrections.PERACID_SHA256

*attribute* · *module attribute*

```python
PERACID_SHA256 = '81a5ffc871ef9fdeb7b3ef508f82a15d3126527a91a47417a62d089bd90ecbad'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L23-L25)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L74-L76)

## particula.dynamics.chemistry.catalog.corrections._direct_issue

*function*

```python
def _direct_issue(record, manifest, edit)
```

Check complete York bytes, parsed evidence and local snapshot ID.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L192-L230)

## particula.dynamics.chemistry.catalog.corrections._entries

*function* · *cached*

```python
def _entries()
```

Keep each entry with its own version and immutable replay digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L125-L137)

## particula.dynamics.chemistry.catalog.corrections._file_issue

*function*

```python
def _file_issue(supplied, expected, mechanism)
```

Validate local filenames and the complete named recipe separately.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L154-L189)

## particula.dynamics.chemistry.catalog.corrections._identities

*function*

```python
def _identities(data)
```

Replace one identity on its specified side of a single channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L93-L122)

## particula.dynamics.chemistry.catalog.corrections._identity_bytes

*function*

```python
def _identity_bytes(asset, digest)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L44-L51)

## particula.dynamics.chemistry.catalog.corrections._issue

*function*

```python
def _issue(record, manifest, edit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L233-L243)

## particula.dynamics.chemistry.catalog.corrections._match

*function*

```python
def _match(record)
```

Allow relabeled advisory matches, never activate from a label.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L140-L151)

## particula.dynamics.chemistry.catalog.corrections._oxygen

*function*

```python
def _oxygen(edit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L270-L283)

## particula.dynamics.chemistry.catalog.corrections._prefix

*function*

```python
def _prefix(edit)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L89-L90)

## particula.dynamics.chemistry.catalog.corrections._selection

*function*

```python
def _selection(lock, identifier)
```

Compile a detached channel change, then add any material-only O2.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L286-L342)

## particula.dynamics.chemistry.catalog.corrections.database_bytes

*function*

```python
def database_bytes()
```

Read the same checked sidecar in a source checkout and a wheel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L36-L41)

## particula.dynamics.chemistry.catalog.corrections.discovery

*function*

```python
def discovery(record, manifest)
```

Describe an alternative and report any missing application evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L246-L267)

## particula.dynamics.chemistry.catalog.corrections.epoxide_bytes

*function*

```python
def epoxide_bytes()
```

Check the ten alternate alkoxy reactants for epoxide cleavage.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L69-L71)

## particula.dynamics.chemistry.catalog.corrections.locked_correction

*function*

```python
def locked_correction(lock)
```

Rebuild every field on replay, even after checksum regeneration.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L350-L366)

## particula.dynamics.chemistry.catalog.corrections.nitrolactone_bytes

*function*

```python
def nitrolactone_bytes()
```

Check the four alkoxy oxidations and their diagnostic OH losses.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L64-L66)

## particula.dynamics.chemistry.catalog.corrections.peracid_bytes

*function*

```python
def peracid_bytes()
```

Check the two geometry-unspecified peracids independently.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L59-L61)

## particula.dynamics.chemistry.catalog.corrections.select

*function*

```python
def select(lock, identifier)
```

Pin one explicit hypothesis with its effective native channel.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L345-L347)

## particula.dynamics.chemistry.catalog.corrections.species_bytes

*function*

```python
def species_bytes()
```

Check the first four identities against the original source pins.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L54-L56)

## particula.dynamics.chemistry.catalog.corrections.uptake_prefixes

*function* · *cached*

```python
def uptake_prefixes() -> tuple[str, ...]
```

Guard oxygen uptake even for a detached ID from an older digest.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/corrections.py#L79-L86)
