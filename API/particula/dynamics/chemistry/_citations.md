# particula.dynamics.chemistry._citations

*module*

Rate laws used by a native gas update, staged until publication.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L1-L1)

## particula.dynamics.chemistry._citations._active

*attribute* · *module attribute*

```python
_active: ContextVar = ContextVar('gas_rate_capture', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L9-L9)

## particula.dynamics.chemistry._citations.GasScope

*class*

```python
class GasScope
```

Keep gas evidence local to one execute call or candidate CPU cycle.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L12-L32)

### particula.dynamics.chemistry._citations.GasScope.gaps

*attribute* · *class attribute* · *instance attribute*

```python
gaps: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L15-L15)

### particula.dynamics.chemistry._citations.GasScope.process

*attribute* · *instance attribute*

```python
process = process
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L18-L18)

### particula.dynamics.chemistry._citations.GasScope.qualified

*attribute* · *instance attribute*

```python
qualified = qualified
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L19-L19)

### particula.dynamics.chemistry._citations.GasScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L21-L22)

### particula.dynamics.chemistry._citations.GasScope.__exit__

*method*

```python
def __exit__(exc_type, exc, tb)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L24-L32)

### particula.dynamics.chemistry._citations.GasScope.__init__

*method*

```python
def __init__(process, qualified)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L17-L19)

## particula.dynamics.chemistry._citations._rate_scopes

*function*

```python
def _rate_scopes(bound)
```

Match declared laws to the compiled table used by native kinetics.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L46-L81)

## particula.dynamics.chemistry._citations.record_rates

*function*

```python
def record_rates(process, bound, stats)
```

Record once per update. Every box evaluates the same channel set.

[View source](https://github.com/uncscode/particula/blob/main/particula/dynamics/chemistry/_citations.py#L35-L43)
