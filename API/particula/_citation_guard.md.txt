# particula._citation_guard

*module*

Cheap context-local checks shared by numerical helpers and capture.

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L1-L1)

## particula._citation_guard._REAL_SCALARS

*attribute* · *module attribute*

```python
_REAL_SCALARS = frozenset((np.dtype(code).type for code in np.typecodes['AllInteger'] + np.typecodes['Float']))
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L85-L88)

## particula._citation_guard.current_witness

*attribute* · *module attribute*

```python
current_witness = transport_witness.get
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L20-L20)

## particula._citation_guard.density_uses

*attribute* · *module attribute*

```python
density_uses: ContextVar[frozenset[str] | None] = ContextVar('brownian_density_uses', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L50-L52)

## particula._citation_guard.seen

*attribute* · *module attribute*

```python
seen: ContextVar[frozenset[str] | None] = ContextVar('citation_seen', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L10-L12)

## particula._citation_guard.seen_marks

*attribute* · *module attribute*

```python
seen_marks = seen.get
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L13-L13)

## particula._citation_guard.transport_witness

*attribute* · *module attribute*

```python
transport_witness: ContextVar = ContextVar('brownian_transport_witness', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L17-L19)

## particula._citation_guard.call_unobserved

*function*

```python
def call_unobserved(func, *args, **kwargs)
```

Isolate an opaque call made during a native query.

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L23-L31)

## particula._citation_guard.native_real

*function*

```python
def native_real(value)
```

Recognize ordinary real operands without invoking numeric overloads.

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L91-L101)

## particula._citation_guard.observed_step

*function*

```python
def observed_step(func)
```

Mask incidental calls and publish only completed native updates.

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L55-L66)

## particula._citation_guard.strategy_query

*function*

```python
def strategy_query(func)
```

Stage a direct kernel or net rate through its final validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L69-L82)

## particula._citation_guard.unqualified

*function*

```python
def unqualified(func)
```

Keep nested calls from an unaudited native owner out of an open scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L34-L46)
