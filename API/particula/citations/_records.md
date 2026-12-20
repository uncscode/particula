# particula.citations._records

*module*

Check the closed catalog record types without optional dependencies.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L1-L1)

## particula.citations._records.CATEGORIES

*attribute* · *module attribute*

```python
CATEGORIES = ('Software', 'Process', 'Implementation', 'Theory', 'Definition', 'Parameterization', 'Validation', 'Dataset')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L17-L26)

## particula.citations._records.PARENT_KINDS

*attribute* · *module attribute*

```python
PARENT_KINDS = {'project': (), 'section': ('project'), 'family': ('project'), 'method': ('section', 'family'), 'implementation': ('method')}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L27-L33)

## particula.citations._records.Record

*attribute* · *module attribute*

```python
Record = dict[str, Any]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L9-L9)

## particula.citations._records.SCHEMA_VERSION

*attribute* · *module attribute*

```python
SCHEMA_VERSION = 1
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L10-L10)

## particula.citations._records.WORK_TYPES

*attribute* · *module attribute*

```python
WORK_TYPES = ('article-journal', 'book', 'software', 'dataset', 'document')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L16-L16)

## particula.citations._records._DNS_LABEL

*attribute* · *module attribute*

```python
_DNS_LABEL = re.compile('[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L15-L15)

## particula.citations._records._DOI

*attribute* · *module attribute*

```python
_DOI = re.compile('10\\.[0-9]{4,9}/' + _NONSPACE_CHARS)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L12-L12)

## particula.citations._records._DOI_CASE

*attribute* · *module attribute*

```python
_DOI_CASE = str.maketrans(ascii_uppercase, ascii_lowercase)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L13-L13)

## particula.citations._records._NONSPACE_CHARS

*attribute* · *module attribute*

```python
_NONSPACE_CHARS = '[^\\s\\x00-\\x1f\\x7f-\\x9f]+'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L11-L11)

## particula.citations._records._URL

*attribute* · *module attribute*

```python
_URL = re.compile('https?://(?:%[0-9A-Fa-f]{2}|[^%\\\\\\s\\x00-\\x1f\\x7f-\\x9f])+')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L14-L14)

## particula.citations._records._array

*function*

```python
def _array(value: object, *, empty: bool = False) -> list
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L69-L72)

## particula.citations._records._host_and_path

*function*

```python
def _host_and_path(url: str) -> tuple[str, str]
```

Accept HTTP(S) URLs with an ASCII DNS host and optional numeric port.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L110-L133)

## particula.citations._records._identifier

*function*

```python
def _identifier(value: object) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L43-L47)

## particula.citations._records._issued

*function*

```python
def _issued(value: object) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L75-L86)

## particula.citations._records._record

*function*

```python
def _record(value: object, required: str, optional: str = '', *, nested: str = '') -> Record
```

Require exact field sets and check all scalar fields as text.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L50-L66)

## particula.citations._records._scope

*function*

```python
def _scope(entry: object) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L192-L200)

## particula.citations._records._text

*function*

```python
def _text(value: object) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L36-L40)

## particula.citations._records._url

*function*

```python
def _url(work: Record) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L142-L157)

## particula.citations._records.doi_key

*function*

```python
def doi_key(doi: str) -> str
```

Fold only ASCII letters for DOI comparison (DOI Handbook §4.3.4).

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L105-L107)

## particula.citations._records.doi_resolver_path

*function*

```python
def doi_resolver_path(url: str) -> str | None
```

Identify a catalog DOI resolver using the validated host.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L136-L139)

## particula.citations._records.isbn_identity

*function*

```python
def isbn_identity(isbn: str) -> str
```

Validate check digits and map ISBN-10 and ISBN-13 to one prefix.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L89-L102)

## particula.citations._records.methods

*function*

```python
def methods(value: object) -> Record
```

Check one versioned file before resolving cross-file identities.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L203-L226)

## particula.citations._records.version

*function*

```python
def version(value: str) -> tuple[int, ...]
```

Parse a release bound numerically, rejecting ambiguous versions.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L185-L189)

## particula.citations._records.works

*function*

```python
def works(value: object) -> list[Record]
```

Validate a CSL JSON array, preserving field and date precision.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_records.py#L160-L182)
