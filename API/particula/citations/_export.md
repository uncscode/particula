# particula.citations._export

*module*

Offline presentation of selected, frozen citation records.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L1-L1)

## particula.citations._export._ACCENTS

*attribute* · *module attribute*

```python
_ACCENTS = dict(zip('̧̀́̂̃̈̊̌', '`\'^~"rvc', strict=True))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L37-L43)

## particula.citations._export._FIELDS

*attribute* · *module attribute*

```python
_FIELDS = {'container-title': 'journal', 'volume': 'volume', 'issue': 'number', 'page': 'pages', 'publisher': 'publisher', 'publisher-place': 'address', 'edition': 'edition', 'DOI': 'doi', 'ISBN': 'isbn', 'URL': 'url', 'note': 'note'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L13-L25)

## particula.citations._export._SPECIAL

*attribute* · *module attribute*

```python
_SPECIAL = {c: '\\' + c for c in '&%$#_{}'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L27-L27)

## particula.citations._export._TYPES

*attribute* · *module attribute*

```python
_TYPES = {'article-journal': 'article', 'book': 'book'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L26-L26)

## particula.citations._export._bib

*function*

```python
def _bib(work: Record) -> tuple[str, list[str]]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L131-L164)

## particula.citations._export._field

*function*

```python
def _field(key: str, value: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L118-L128)

## particula.citations._export._name

*function*

```python
def _name(name: Record, *, bib: bool = False) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L84-L115)

## particula.citations._export._single_group

*function*

```python
def _single_group(text: str) -> bool
```

Recognize one outer group in the balanced output of the TeX encoder.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L69-L81)

## particula.citations._export._tex

*function*

```python
def _tex(text: str) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L46-L66)

## particula.citations._export.explain

*function*

```python
def explain(data: Record, key: str) -> str
```

Show every recorded association, including its original priority.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L167-L189)

## particula.citations._export.export

*function*

```python
def export(data: Record, path: Path, format: str) -> tuple[str, ...]
```

Write UTF-8 output and return per-work conversion losses.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L250-L308)

## particula.citations._export.render

*function*

```python
def render(data: Record, *, markdown: bool = False) -> str
```

Group selected references and disclose coverage for each execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_export.py#L192-L247)
