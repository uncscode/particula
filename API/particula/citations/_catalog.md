# particula.citations._catalog

*module*

Load the internal citation catalog on demand from package resources.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L1-L1)

## particula.citations._catalog.Catalog

*class* · *dataclass*

```python
class Catalog
```

Validated records keyed independently of directory layout.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L16-L24)

### particula.citations._catalog.Catalog.aliases

*attribute* · *instance attribute*

```python
aliases: dict[str, Record]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L23-L23)

### particula.citations._catalog.Catalog.dois

*attribute* · *instance attribute*

```python
dois: dict[str, str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L24-L24)

### particula.citations._catalog.Catalog.rules

*attribute* · *instance attribute*

```python
rules: list[Record]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L22-L22)

### particula.citations._catalog.Catalog.scopes

*attribute* · *instance attribute*

```python
scopes: dict[str, Record]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L21-L21)

### particula.citations._catalog.Catalog.works

*attribute* · *instance attribute*

```python
works: dict[str, Record]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L20-L20)

### particula.citations._catalog.Catalog.__init__

*method*

```python
def __init__(works: dict[str, Record], scopes: dict[str, Record], rules: list[Record], aliases: dict[str, Record], dois: dict[str, str]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L0-L0)

## particula.citations._catalog._check_rules

*function*

```python
def _check_rules(catalog: Catalog) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L126-L152)

## particula.citations._catalog._claim

*function*

```python
def _claim(index: dict[str, T], key: str, value: T) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L76-L79)

## particula.citations._catalog._files

*function*

```python
def _files(root: Traversable) -> Iterator[Traversable]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L54-L59)

## particula.citations._catalog._identities

*function*

```python
def _identities(works: dict[str, Record], aliases: list[Record]) -> tuple[dict[str, Record], dict[str, str]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L82-L110)

## particula.citations._catalog._parents

*function*

```python
def _parents(scopes: dict[str, Record]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L113-L123)

## particula.citations._catalog._reject_number

*function*

```python
def _reject_number(token: str) -> NoReturn
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L36-L38)

## particula.citations._catalog._unique_fields

*function*

```python
def _unique_fields(pairs: list[tuple[str, Any]]) -> Record
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L27-L33)

## particula.citations._catalog.assemble

*function*

```python
def assemble(works: dict[str, Record], scopes: dict[str, Record], rules: list[Record], aliases: list[Record]) -> Catalog
```

Check catalog relationships, including embedded snapshot subsets.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L175-L201)

## particula.citations._catalog.documents

*function*

```python
def documents(root: Traversable) -> Iterator[tuple[Traversable, Any]]
```

Read only the two documented file formats, including nested topics.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L62-L73)

## particula.citations._catalog.load_catalog

*function*

```python
def load_catalog(root: Traversable | None = None) -> Catalog
```

Validate all catalog files together, with no network or checkout.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L155-L172)

## particula.citations._catalog.read_json

*function*

```python
def read_json(path: Traversable) -> Any
```

Parse strict UTF-8 catalog JSON before any schema validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_catalog.py#L41-L51)
