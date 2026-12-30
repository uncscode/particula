# particula.particles._property_citations

*module*

Stage direct CPU property uses until a native calculation succeeds.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L1-L1)

## particula.particles._property_citations.AIR

*attribute* · *module attribute*

```python
AIR = _VISCOSITY | _PATH | {'particle.transport.knudsen.numpy', 'particle.transport.slip.numpy'}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L18-L25)

## particula.particles._property_citations._F

*attribute* · *module attribute*

```python
_F = TypeVar('_F', bound=Callable)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L27-L27)

## particula.particles._property_citations._selected

*attribute* · *module attribute*

```python
_selected: ContextVar[frozenset[str] | None] = ContextVar('particle_property_uses', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L29-L31)

## particula.particles._property_citations._completed

*function*

```python
def _completed(inputs, result, uses, spectrum, positive)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L137-L150)

## particula.particles._property_citations._finite

*function*

```python
def _finite(value)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L65-L68)

## particula.particles._property_citations._operand

*function*

```python
def _operand(name, value, depth=0)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L111-L134)

## particula.particles._property_citations.activation_uses

*function*

```python
def activation_uses(kappa) -> None
```

Separate wettable insoluble seeds from finite solute effects.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L199-L205)

## particula.particles._property_citations.checked

*function*

```python
def checked(actual: _F, original: _F) -> _F
```

Check the binding used, even if a replacement restores itself.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L58-L62)

## particula.particles._property_citations.counts_fit_sum

*function*

```python
def counts_fit_sum(population, eligible)
```

Check integer activation totals before crediting a native reduction.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L91-L108)

## particula.particles._property_citations.legacy_counts_supported

*function*

```python
def legacy_counts_supported(concentration, volume)
```

Check the operands before a legacy concentration becomes a count.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L71-L88)

## particula.particles._property_citations.observing

*function*

```python
def observing() -> bool
```

Whether the active property can still publish evidence.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L34-L36)

## particula.particles._property_citations.positive_intermediates

*function*

```python
def positive_intermediates(*quantities) -> None
```

Require finite positive intermediates through the calculation.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L39-L42)

## particula.particles._property_citations.property_query

*function*

```python
def property_query(*scopes: str, spectrum: bool = False, positive: bool = False) -> Callable[[_F], _F]
```

Isolate validation, diagnostics and nested calls from direct credit.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L153-L196)

## particula.particles._property_citations.require_native

*function*

```python
def require_native(condition) -> None
```

Discard the chain if any consumed helper or intermediate is opaque.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L52-L55)

## particula.particles._property_citations.select

*function*

```python
def select(*scopes: str) -> None
```

Add an evaluated branch, ignoring masked and unqualified queries.

[View source](https://github.com/uncscode/particula/blob/main/particula/particles/_property_citations.py#L45-L49)
