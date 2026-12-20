# particula.citations._collection

*module*

Context-local execution evidence for explicitly enrolled call boundaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L1-L1)

## particula.citations._collection._active

*attribute* · *module attribute*

```python
_active: ContextVar[dict[tuple, _Frame]] = ContextVar('citation_frames')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L52-L52)

## particula.citations._collection._context_check

*attribute* · *module attribute*

```python
_context_check: ContextVar[None] = ContextVar('citation_opening_context')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L28-L28)

## particula.citations._collection.Collection

*class*

```python
class Collection
```

Read a frozen report after a successful collection scope exits.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L269-L310)

### particula.citations._collection.Collection._completion

*attribute* · *instance attribute*

```python
_completion: _Completion | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L275-L275)

### particula.citations._collection.Collection._execution

*attribute* · *instance attribute*

```python
_execution = str(uuid4())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L274-L274)

### particula.citations._collection.Collection._label

*attribute* · *instance attribute*

```python
_label = label
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L273-L273)

### particula.citations._collection.Collection._report

*attribute* · *instance attribute*

```python
_report: _runs.Report | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L276-L276)

### particula.citations._collection.Collection.__init__

*method*

```python
def __init__(label: str | None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L272-L276)

### particula.citations._collection.Collection.cite

*method*

```python
def cite() -> _runs.Report
```

Resolve accepted calls and explicitly linked inputs once.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L278-L310)

## particula.citations._collection._Attempt

*class*

```python
class _Attempt(_Boundary)
```

Bases: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L204-L224)

### particula.citations._collection._Attempt._entered

*attribute* · *instance attribute*

```python
_entered = False
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L142-L142)

### particula.citations._collection._Attempt._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L141-L141)

### particula.citations._collection._Attempt.__enter__

*method*

```python
def __enter__() -> Callable[[], None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L205-L207)

### particula.citations._collection._Attempt._accept

*method*

```python
def _accept() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L209-L213)

### particula.citations._collection._Attempt._commit

*method*

```python
def _commit(frame: _Frame) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L215-L224)

### particula.citations._collection._Attempt.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L151-L167)

### particula.citations._collection._Attempt.__init__

*method*

```python
def __init__()
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L140-L142)

### particula.citations._collection._Attempt._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L144-L149)

### particula.citations._collection._Attempt._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L169-L188)

## particula.citations._collection._Boundary

*class*

```python
class _Boundary
```

Validate exit before consuming any state needed by the opening owner.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L137-L191)

### particula.citations._collection._Boundary._entered

*attribute* · *instance attribute*

```python
_entered = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L142-L142)

### particula.citations._collection._Boundary._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L141-L141)

### particula.citations._collection._Boundary.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L151-L167)

### particula.citations._collection._Boundary.__init__

*method*

```python
def __init__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L140-L142)

### particula.citations._collection._Boundary._commit

*method*

```python
def _commit(frame: _Frame) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L190-L191)

### particula.citations._collection._Boundary._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L144-L149)

### particula.citations._collection._Boundary._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L169-L188)

## particula.citations._collection._Collector

*class*

```python
class _Collector(_Boundary)
```

Bases: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L313-L326)

### particula.citations._collection._Collector._label

*attribute* · *instance attribute*

```python
_label = label
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L316-L316)

### particula.citations._collection._Collector._run

*attribute* · *instance attribute*

```python
_run: Collection
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L317-L317)

### particula.citations._collection._Collector._entered

*attribute* · *instance attribute*

```python
_entered = False
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L142-L142)

### particula.citations._collection._Collector._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L141-L141)

### particula.citations._collection._Collector.__enter__

*method*

```python
def __enter__() -> Collection
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L319-L323)

### particula.citations._collection._Collector.__init__

*method*

```python
def __init__(label: str | None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L314-L317)

### particula.citations._collection._Collector._commit

*method*

```python
def _commit(frame: _Frame) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L325-L326)

### particula.citations._collection._Collector.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L151-L167)

### particula.citations._collection._Collector._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L144-L149)

### particula.citations._collection._Collector._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L169-L188)

## particula.citations._collection._Completion

*class* · *dataclass*

```python
class _Completion
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L263-L266)

### particula.citations._collection._Completion.sources

*attribute* · *instance attribute*

```python
sources: frozenset[_runs.Report]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L266-L266)

### particula.citations._collection._Completion.uses

*attribute* · *instance attribute*

```python
uses: frozenset[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L265-L265)

### particula.citations._collection._Completion.__init__

*method*

```python
def __init__(uses: frozenset[str], sources: frozenset[_runs.Report]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L0-L0)

## particula.citations._collection._DiscardedScopeError

*class*

```python
class _DiscardedScopeError(RuntimeError)
```

Bases: `RuntimeError`

The opening context consumed an out-of-order scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L93-L94)

## particula.citations._collection._Frame

*class* · *dataclass*

```python
class _Frame
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L40-L47)

### particula.citations._collection._Frame.accepted

*attribute* · *class attribute* · *instance attribute*

```python
accepted: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L45-L45)

### particula.citations._collection._Frame.key

*attribute* · *instance attribute*

```python
key: _Scope
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L43-L43)

### particula.citations._collection._Frame.masked

*attribute* · *class attribute* · *instance attribute*

```python
masked: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L44-L44)

### particula.citations._collection._Frame.owner

*attribute* · *instance attribute*

```python
owner: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L42-L42)

### particula.citations._collection._Frame.sources

*attribute* · *class attribute* · *instance attribute*

```python
sources: frozenset[_runs.Report] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L47-L47)

### particula.citations._collection._Frame.uses

*attribute* · *class attribute* · *instance attribute*

```python
uses: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L46-L46)

### particula.citations._collection._Frame.__init__

*method*

```python
def __init__(owner: tuple, key: _Scope, masked: bool = False, accepted: bool = False, uses: frozenset[str] = frozenset(), sources: frozenset[_runs.Report] = frozenset()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L0-L0)

## particula.citations._collection._Scope

*class* · *dataclass*

```python
class _Scope
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L31-L37)

### particula.citations._collection._Scope.boundary

*attribute* · *instance attribute*

```python
boundary: ReferenceType[_Boundary]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L36-L36)

### particula.citations._collection._Scope.closed

*attribute* · *class attribute* · *instance attribute*

```python
closed: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L37-L37)

### particula.citations._collection._Scope.context_token

*attribute* · *instance attribute*

```python
context_token: Token[None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L35-L35)

### particula.citations._collection._Scope.owner

*attribute* · *instance attribute*

```python
owner: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L33-L33)

### particula.citations._collection._Scope.parent

*attribute* · *instance attribute*

```python
parent: _Frame | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L34-L34)

### particula.citations._collection._Scope.__init__

*method*

```python
def __init__(owner: tuple, parent: _Frame | None, context_token: Token[None], boundary: ReferenceType[_Boundary], closed: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L0-L0)

## particula.citations._collection._Suppression

*class*

```python
class _Suppression(_Boundary)
```

Bases: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L194-L196)

### particula.citations._collection._Suppression._entered

*attribute* · *instance attribute*

```python
_entered = False
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L142-L142)

### particula.citations._collection._Suppression._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L141-L141)

### particula.citations._collection._Suppression.__enter__

*method*

```python
def __enter__() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L195-L196)

### particula.citations._collection._Suppression.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L151-L167)

### particula.citations._collection._Suppression.__init__

*method*

```python
def __init__()
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L140-L142)

### particula.citations._collection._Suppression._commit

*method*

```python
def _commit(frame: _Frame) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L190-L191)

### particula.citations._collection._Suppression._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L144-L149)

### particula.citations._collection._Suppression._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L169-L188)

## particula.citations._collection._bind

*function*

```python
def _bind(frame: _Frame | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L78-L84)

## particula.citations._collection._check_exit_owner

*function*

```python
def _check_exit_owner(key: _Scope) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L97-L107)

## particula.citations._collection._close

*function*

```python
def _close(key: _Scope) -> _Frame
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L110-L120)

## particula.citations._collection._current

*function*

```python
def _current() -> _Frame | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L73-L75)

## particula.citations._collection._live

*function*

```python
def _live(frame: _Frame | None) -> _Frame | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L55-L61)

## particula.citations._collection._noop

*function*

```python
def _noop() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L259-L260)

## particula.citations._collection._open

*function*

```python
def _open(boundary: _Boundary, *, masked: bool = False) -> _Scope
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L87-L90)

## particula.citations._collection._owner

*function*

```python
def _owner() -> tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L18-L23)

## particula.citations._collection._top

*function*

```python
def _top() -> _Frame | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L64-L70)

## particula.citations._collection.attempt

*function*

```python
def attempt() -> _Attempt
```

Stage candidate uses. Call the yielded accept function on selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L227-L229)

## particula.citations._collection.collect

*function*

```python
def collect(label: str | None = None) -> _Collector
```

Collect successful enrolled calls in an independent task-local scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L329-L331)

## particula.citations._collection.inherit

*function*

```python
def inherit(source: _runs.Report) -> None
```

Link the frozen reports of inputs that contributed to this result.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L130-L134)

## particula.citations._collection.mark

*function*

```python
def mark(scope: str) -> None
```

Record an enrolled result at its successful selection point.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L123-L127)

## particula.citations._collection.successful

*function*

```python
def successful(scope: str)
```

Enroll a synchronous query for which every normal return contributes.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L232-L256)

## particula.citations._collection.suppress

*function*

```python
def suppress() -> _Suppression
```

Mask helpers during validation or execution by an unaudited owner.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L199-L201)
