# particula.dynamics.chemistry.catalog.camx

*module*

Read CAMx numbered rate decks and PMCAMx-SR precursor yield tables.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L1-L1)

## particula.dynamics.chemistry.catalog.camx.CB6R5

*attribute* · *module attribute*

```python
CB6R5 = '8d267b966a4cf3d9be236f4bbed5fdd52bd3cfe3e463f97c454aa7a9807bfe25'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L18-L18)

## particula.dynamics.chemistry.catalog.camx.SR_CB05

*attribute* · *module attribute*

```python
SR_CB05 = 'd0a18f9beff7538e20238220e7f57dbc3a49e7ceb134001db6d49b6b4cd1fec9'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L19-L19)

## particula.dynamics.chemistry.catalog.camx.TITRATION_DECKS

*attribute* · *module attribute*

```python
TITRATION_DECKS = {'camx': {CB6R5}, 'pmcamx': {SR_CB05}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L20-L20)

## particula.dynamics.chemistry.catalog.camx._deck_entry

*function*

```python
def _deck_entry(raw, line_num, pinned, units, photo, listings, tables)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L143-L185)

## particula.dynamics.chemistry.catalog.camx._deck_header

*function*

```python
def _deck_header(lines)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L100-L114)

## particula.dynamics.chemistry.catalog.camx._deck_rate

*function*

```python
def _deck_rate(kind, values)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L117-L125)

## particula.dynamics.chemistry.catalog.camx._deck_units

*function*

```python
def _deck_units(pinned, header)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L128-L140)

## particula.dynamics.chemistry.catalog.camx._photo_header

*function*

```python
def _photo_header(fields)
```

Validate explicitly listed links without inferring an omitted list.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L65-L97)

## particula.dynamics.chemistry.catalog.camx._photo_metadata

*function*

```python
def _photo_metadata(label, primary, links, complete)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L188-L195)

## particula.dynamics.chemistry.catalog.camx._primary_ids

*function*

```python
def _primary_ids(previous, value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L54-L62)

## particula.dynamics.chemistry.catalog.camx._soap_aging

*function*

```python
def _soap_aging(text)
```

Read the literal bin gain terms in the published SOAP aging loops.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L333-L388)

## particula.dynamics.chemistry.catalog.camx._soap_tables

*function*

```python
def _soap_tables(text)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L233-L264)

## particula.dynamics.chemistry.catalog.camx.equations

*function*

```python
def equations(text)
```

Read a CAMx mech.* stoichiometry listing and continuation lines.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L23-L51)

## particula.dynamics.chemistry.catalog.camx.rate_deck

*function*

```python
def rate_deck(text, source, digest, listings, tables, *, retain_photo=False)
```

Join numbered rate rows to an optional matching mechanism listing.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L198-L230)

## particula.dynamics.chemistry.catalog.camx.soap

*function*

```python
def soap(text, digest=None)
```

Inventory PMCAMx-SR SOAP precursor rates and paired NOx yield tables.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/catalog/camx.py#L267-L330)
