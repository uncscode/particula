# particula._citation_guard

*module*

Cheap context-local checks shared by numerical helpers and capture.

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L1-L1)

## particula._citation_guard.current_witness

*attribute* · *module attribute*

```python
current_witness = transport_witness.get
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L18-L18)

## particula._citation_guard.seen

*attribute* · *module attribute*

```python
seen: ContextVar[frozenset[str] | None] = ContextVar('citation_seen', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L8-L10)

## particula._citation_guard.seen_marks

*attribute* · *module attribute*

```python
seen_marks = seen.get
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L11-L11)

## particula._citation_guard.transport_witness

*attribute* · *module attribute*

```python
transport_witness: ContextVar = ContextVar('brownian_transport_witness', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L15-L17)

## particula._citation_guard.call_unobserved

*function*

```python
def call_unobserved(func, *args, **kwargs)
```

Isolate an opaque call made during a native query.

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L21-L29)

## particula._citation_guard.strategy_query

*function*

```python
def strategy_query(func)
```

Stage a direct kernel or net rate through its final validation.

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L47-L60)

## particula._citation_guard.unqualified

*function*

```python
def unqualified(func)
```

Keep nested calls from an unaudited native owner out of an open scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/_citation_guard.py#L32-L44)
