# particula.execution._cpu_kernel_citations

*module*

Stage evidence at actual native composite returns, outside scalar kernels.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L1-L1)

## particula.execution._cpu_kernel_citations._NATIVE_GAIN

*attribute* · *module attribute*

```python
_NATIVE_GAIN = rates.CoagulationStrategyABC.gain_rate
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L51-L51)

## particula.execution._cpu_kernel_citations._NATIVE_KERNEL

*attribute* · *module attribute*

```python
_NATIVE_KERNEL = composite.CombineCoagulationStrategy.kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L49-L49)

## particula.execution._cpu_kernel_citations._NATIVE_LOSS

*attribute* · *module attribute*

```python
_NATIVE_LOSS = rates.CoagulationStrategyABC.loss_rate
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L50-L50)

## particula.execution._cpu_kernel_citations._RULES

*attribute* · *module attribute*

```python
_RULES: dict[tuple[type, object], str] = {}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L27-L27)

## particula.execution._cpu_kernel_citations._SHEAR_KERNEL

*attribute* · *module attribute*

```python
_SHEAR_KERNEL = TurbulentShearCoagulationStrategy.kernel
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L52-L52)

## particula.execution._cpu_kernel_citations._SHEAR_LAW

*attribute* · *module attribute*

```python
_SHEAR_LAW = vars(_SHEAR_KERNEL)['_coagulation_material_kernel']
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L53-L53)

## particula.execution._cpu_kernel_citations._custom_net_rate

*attribute* · *module attribute*

```python
_custom_net_rate: ContextVar[bool] = ContextVar('custom_net_rate', default=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L67-L69)

## particula.execution._cpu_kernel_citations._net_result

*attribute* · *module attribute*

```python
_net_result: ContextVar[tuple | None] = ContextVar('net_result', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L64-L64)

## particula.execution._cpu_kernel_citations._pending

*attribute* · *module attribute*

```python
_pending: ContextVar[_PendingRates | None] = ContextVar('pending_composite_rates', default=None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L43-L45)

## particula.execution._cpu_kernel_citations._results

*attribute* · *module attribute*

```python
_results: ContextVar[frozenset] = ContextVar('native_composite_results')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L30-L30)

## particula.execution._cpu_kernel_citations._unqualified

*attribute* · *module attribute*

```python
_unqualified: ContextVar[bool] = ContextVar('unqualified_composite_rates', default=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L46-L48)

## particula.execution._cpu_kernel_citations.KernelScope

*class*

```python
class KernelScope
```

Observe one qualified process on its opening task, thread and process.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L72-L264)

### particula.execution._cpu_kernel_citations.KernelScope.children

*attribute* · *instance attribute*

```python
children = children
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L77-L77)

### particula.execution._cpu_kernel_citations.KernelScope.nested

*attribute* · *instance attribute*

```python
nested = nested
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L76-L76)

### particula.execution._cpu_kernel_citations.KernelScope.open

*attribute* · *instance attribute*

```python
open = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L79-L79)

### particula.execution._cpu_kernel_citations.KernelScope.owner

*attribute* · *instance attribute*

```python
owner = _owner()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L78-L78)

### particula.execution._cpu_kernel_citations.KernelScope.__enter__

*method*

```python
def __enter__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L81-L89)

### particula.execution._cpu_kernel_citations.KernelScope.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L91-L134)

### particula.execution._cpu_kernel_citations.KernelScope.__init__

*method*

```python
def __init__(children, *, nested=False)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L75-L79)

### particula.execution._cpu_kernel_citations.KernelScope.admits

*method*

```python
def admits(children)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L141-L144)

### particula.execution._cpu_kernel_citations.KernelScope.check_kernel

*method*

```python
def check_kernel(strategy, method)
```

Require the actual outer kernel callable to be native.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L136-L139)

### particula.execution._cpu_kernel_citations.KernelScope.consume

*method*

```python
def consume(strategy, kernel, loss_method, loss, gain_method, gain, net)
```

Commit only the exact gain and loss returns used by net rate.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L221-L253)

### particula.execution._cpu_kernel_citations.KernelScope.kernel

*method*

```python
def kernel(method, material, matrix)
```

Follow the exact native sum through conversion or slot padding.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L179-L190)

### particula.execution._cpu_kernel_citations.KernelScope.rate_return

*method*

```python
def rate_return(role, function, kernel, result, mode=None)
```

Pin only a canonical numerical return for this exact matrix.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L192-L219)

### particula.execution._cpu_kernel_citations.KernelScope.sum

*method*

```python
def sum(children, particle, temperature, pressure, exclude_self_pairs, mode)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L146-L177)

### particula.execution._cpu_kernel_citations.KernelScope.updated

*method*

```python
def updated(rate, native_dispatch)
```

Credit the net rate used in the accepted density write.

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L255-L264)

## particula.execution._cpu_kernel_citations._PendingRates

*class*

```python
class _PendingRates(NamedTuple)
```

Bases: `NamedTuple`

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L33-L40)

### particula.execution._cpu_kernel_citations._PendingRates.empty_gain

*attribute* · *class attribute* · *instance attribute*

```python
empty_gain: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L39-L39)

### particula.execution._cpu_kernel_citations._PendingRates.gain

*attribute* · *class attribute* · *instance attribute*

```python
gain: ReferenceType | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L37-L37)

### particula.execution._cpu_kernel_citations._PendingRates.kernel

*attribute* · *instance attribute*

```python
kernel: ReferenceType
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L34-L34)

### particula.execution._cpu_kernel_citations._PendingRates.loss

*attribute* · *class attribute* · *instance attribute*

```python
loss: ReferenceType | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L36-L36)

### particula.execution._cpu_kernel_citations._PendingRates.loss_scope

*attribute* · *class attribute* · *instance attribute*

```python
loss_scope: str | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L38-L38)

### particula.execution._cpu_kernel_citations._PendingRates.results

*attribute* · *instance attribute*

```python
results: frozenset
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L35-L35)

### particula.execution._cpu_kernel_citations._PendingRates.vacant

*attribute* · *class attribute* · *instance attribute*

```python
vacant: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L40-L40)

## particula.execution._cpu_kernel_citations._bound_to

*function*

```python
def _bound_to(method, obj, function)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L56-L61)

## particula.execution._cpu_kernel_citations._execute_child

*function*

```python
def _execute_child(results, strategy, method, law, particle, temperature, pressure, options)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L285-L362)

## particula.execution._cpu_kernel_citations._observed_sum

*function*

```python
def _observed_sum(children, particle, temperature, pressure, exclude_self_pairs, mode, results)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/execution/_cpu_kernel_citations.py#L267-L282)
