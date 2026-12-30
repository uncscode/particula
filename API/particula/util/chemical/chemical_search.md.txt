# particula.util.chemical.chemical_search

*module*

Resolve identifiers or suggest a name from the chemicals index.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_search.py#L1-L1)

## particula.util.chemical.chemical_search._db_lock

*attribute* · *module attribute*

```python
_db_lock = Lock()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_search.py#L16-L16)

## particula.util.chemical.chemical_search._closest_name

*function*

```python
def _closest_name(identifier, candidates)
```

Use a known match to tighten the bound without excluding ties.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_search.py#L99-L129)

## particula.util.chemical.chemical_search._resolve

*function*

```python
def _resolve(identifier)
```

Return the result and its successful lookup path together.

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_search.py#L53-L96)

## particula.util.chemical.chemical_search.get_chemical_search

*function*

```python
def get_chemical_search(identifier: str) -> str
```

Check an identifier, then try a close match against indexed names.

**Parameters**

- `identifier` (`str`) — Chemical name, formula, InChI or CAS registry number.

**Returns**

- (`str`) — The original input if ``CAS_from_any`` resolves it. Otherwise,
- (`str`) — ``difflib.get_close_matches`` suggests one name with a similarity
- (`str`) — score of at least 0.6, or the function returns ``"No Match"``.
- (`str`) — Check the suggested identity before using its properties.

**Raises**

- `ImportError` — If the optional chemical packages are unavailable.

**Examples**

``` py title="Check a name and suggest a spelling"
from particula.util import get_chemical_search
assert get_chemical_search("water") == "water"
assert get_chemical_search("watr") == "water"
```

> **References**
>
> - [Chemical metadata](https://chemicals.readthedocs.io/chemicals.identifiers.html)
> - [Sequence matching](https://docs.python.org/3/library/difflib.html)

[View source](https://github.com/uncscode/particula/blob/main/particula/util/chemical/chemical_search.py#L19-L50)
