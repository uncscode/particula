# particula.execution._cpu_kernel_citations

*module*

Stage evidence at actual native composite returns, outside scalar kernels.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L1-L1)

## particula.execution._cpu_kernel_citations._NATIVE_GAIN

*attribute* · *module attribute*

```python
_NATIVE_GAIN = rates.CoagulationStrategyABC.gain_rate
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L146-L146)

## particula.execution._cpu_kernel_citations._NATIVE_KERNEL

*attribute* · *module attribute*

```python
_NATIVE_KERNEL = composite.CombineCoagulationStrategy.kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L144-L144)

## particula.execution._cpu_kernel_citations._NATIVE_LOSS

*attribute* · *module attribute*

```python
_NATIVE_LOSS = rates.CoagulationStrategyABC.loss_rate
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L145-L145)

## particula.execution._cpu_kernel_citations._RULES

*attribute* · *module attribute*

```python
_RULES: dict[tuple[type, object], str] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L33-L33)

## particula.execution._cpu_kernel_citations._SHEAR_KERNEL

*attribute* · *module attribute*

```python
_SHEAR_KERNEL = shear._NATIVE_KERNEL
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L147-L147)

## particula.execution._cpu_kernel_citations._SHEAR_LAW

*attribute* · *module attribute*

```python
_SHEAR_LAW = shear._NATIVE_LAW
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L148-L148)

## particula.execution._cpu_kernel_citations._custom_net_rate

*attribute* · *module attribute*

```python
_custom_net_rate: ContextVar[bool] = ContextVar('custom_net_rate', default=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L162-L164)

## particula.execution._cpu_kernel_citations._net_result

*attribute* · *module attribute*

```python
_net_result: ContextVar[tuple | None] = ContextVar('net_result', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L159-L159)

## particula.execution._cpu_kernel_citations._pending

*attribute* · *module attribute*

```python
_pending: ContextVar[_PendingRates | None] = ContextVar('pending_composite_rates', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L138-L140)

## particula.execution._cpu_kernel_citations._results

*attribute* · *module attribute*

```python
_results: ContextVar[frozenset] = ContextVar('native_composite_results')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L36-L36)

## particula.execution._cpu_kernel_citations._unqualified

*attribute* · *module attribute*

```python
_unqualified: ContextVar[bool] = ContextVar('unqualified_composite_rates', default=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L141-L143)

## particula.execution._cpu_kernel_citations.KernelScope

*class*

```python
class KernelScope
```

Observe one qualified process on its opening task, thread and process.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L167-L360)

### particula.execution._cpu_kernel_citations.KernelScope.children

*attribute* · *instance attribute*

```python
children = children
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L172-L172)

### particula.execution._cpu_kernel_citations.KernelScope.nested

*attribute* · *instance attribute*

```python
nested = nested
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L171-L171)

### particula.execution._cpu_kernel_citations.KernelScope.open

*attribute* · *instance attribute*

```python
open = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L174-L174)

### particula.execution._cpu_kernel_citations.KernelScope.owner

*attribute* · *instance attribute*

```python
owner = _owner()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L173-L173)

### particula.execution._cpu_kernel_citations.KernelScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L176-L184)

### particula.execution._cpu_kernel_citations.KernelScope.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L186-L230)

### particula.execution._cpu_kernel_citations.KernelScope.__init__

*method*

```python
def __init__(children, *, nested=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L170-L174)

### particula.execution._cpu_kernel_citations.KernelScope.admits

*method*

```python
def admits(children)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L237-L240)

### particula.execution._cpu_kernel_citations.KernelScope.check_kernel

*method*

```python
def check_kernel(strategy, method)
```

Require the actual outer kernel callable to be native.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L232-L235)

### particula.execution._cpu_kernel_citations.KernelScope.consume

*method*

```python
def consume(strategy, kernel, loss_method, loss, gain_method, gain, net)
```

Commit only the exact gain and loss returns used by net rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L317-L349)

### particula.execution._cpu_kernel_citations.KernelScope.kernel

*method*

```python
def kernel(method, material, matrix)
```

Follow the exact native sum through conversion or slot padding.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L275-L286)

### particula.execution._cpu_kernel_citations.KernelScope.rate_return

*method*

```python
def rate_return(role, function, kernel, result, mode=None)
```

Pin only a canonical numerical return for this exact matrix.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L288-L315)

### particula.execution._cpu_kernel_citations.KernelScope.sum

*method*

```python
def sum(children, particle, temperature, pressure, exclude_self_pairs, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L242-L273)

### particula.execution._cpu_kernel_citations.KernelScope.updated

*method*

```python
def updated(rate, native_dispatch)
```

Credit the net rate used in the accepted density write.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L351-L360)

## particula.execution._cpu_kernel_citations._ChildResults

*class*

```python
class _ChildResults
```

Keep child evidence local to one material sum.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L62-L135)

### particula.execution._cpu_kernel_citations._ChildResults.dtype

*attribute* · *instance attribute*

```python
dtype = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L68-L68)

### particula.execution._cpu_kernel_citations._ChildResults.entries

*attribute* · *instance attribute*

```python
entries = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L66-L66)

### particula.execution._cpu_kernel_citations._ChildResults.shear

*attribute* · *instance attribute*

```python
shear = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L67-L67)

### particula.execution._cpu_kernel_citations._ChildResults.__init__

*method*

```python
def __init__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L65-L68)

### particula.execution._cpu_kernel_citations._ChildResults._add_shear

*method*

```python
def _add_shear(terms)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L70-L82)

### particula.execution._cpu_kernel_citations._ChildResults.include

*method*

```python
def include(nested, result)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L105-L119)

### particula.execution._cpu_kernel_citations._ChildResults.pending

*method*

```python
def pending(result, exclude_self_pairs)
```

Apply the material mask before restoring vacant slots.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L121-L135)

### particula.execution._cpu_kernel_citations._ChildResults.record

*method*

```python
def record(cls, uses, matrix)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L84-L103)

## particula.execution._cpu_kernel_citations._PendingRates

*class*

```python
class _PendingRates(NamedTuple)
```

Bases: `NamedTuple`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L51-L59)

### particula.execution._cpu_kernel_citations._PendingRates.empty_gain

*attribute* · *class attribute* · *instance attribute*

```python
empty_gain: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L57-L57)

### particula.execution._cpu_kernel_citations._PendingRates.gain

*attribute* · *class attribute* · *instance attribute*

```python
gain: ReferenceType | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L55-L55)

### particula.execution._cpu_kernel_citations._PendingRates.kernel

*attribute* · *instance attribute*

```python
kernel: ReferenceType
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L52-L52)

### particula.execution._cpu_kernel_citations._PendingRates.loss

*attribute* · *class attribute* · *instance attribute*

```python
loss: ReferenceType | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L54-L54)

### particula.execution._cpu_kernel_citations._PendingRates.loss_scope

*attribute* · *class attribute* · *instance attribute*

```python
loss_scope: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L56-L56)

### particula.execution._cpu_kernel_citations._PendingRates.results

*attribute* · *instance attribute*

```python
results: frozenset
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L53-L53)

### particula.execution._cpu_kernel_citations._PendingRates.shear

*attribute* · *class attribute* · *instance attribute*

```python
shear: _ShearTerms | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L59-L59)

### particula.execution._cpu_kernel_citations._PendingRates.vacant

*attribute* · *class attribute* · *instance attribute*

```python
vacant: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L58-L58)

## particula.execution._cpu_kernel_citations._ShearTerms

*class*

```python
class _ShearTerms(NamedTuple)
```

Bases: `NamedTuple`

A confirmed off-diagonal contribution or entries awaiting rounding.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L39-L48)

### particula.execution._cpu_kernel_citations._ShearTerms.off_diagonal

*attribute* · *class attribute* · *instance attribute*

```python
off_diagonal: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L42-L42)

### particula.execution._cpu_kernel_citations._ShearTerms.values

*attribute* · *class attribute* · *instance attribute*

```python
values: np.ndarray | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L43-L43)

### particula.execution._cpu_kernel_citations._ShearTerms.survives

*method*

```python
def survives()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L45-L48)

## particula.execution._cpu_kernel_citations._bound_to

*function*

```python
def _bound_to(method, obj, function)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L151-L156)

## particula.execution._cpu_kernel_citations._execute_child

*function*

```python
def _execute_child(results, strategy, method, law, particle, temperature, pressure, options)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L381-L467)

## particula.execution._cpu_kernel_citations._observed_sum

*function*

```python
def _observed_sum(children, particle, temperature, pressure, exclude_self_pairs, mode, results)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L363-L378)
