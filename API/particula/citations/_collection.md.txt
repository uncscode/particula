# particula.citations._collection

*module*

Context-local execution evidence for explicitly enrolled call boundaries.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L1-L1)

## particula.citations._collection._active

*attribute* · *module attribute*

```python
_active: ContextVar[dict[tuple, _Frame]] = ContextVar('citation_frames')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L55-L55)

## particula.citations._collection._context_check

*attribute* · *module attribute*

```python
_context_check: ContextVar[None] = ContextVar('citation_opening_context')
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L30-L30)

## particula.citations._collection.Collection

*class*

```python
class Collection
```

Read a frozen report after a successful collection scope exits.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L293-L337)

### particula.citations._collection.Collection._completion

*attribute* · *instance attribute*

```python
_completion: _Completion | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L299-L299)

### particula.citations._collection.Collection._execution

*attribute* · *instance attribute*

```python
_execution = str(uuid4())
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L298-L298)

### particula.citations._collection.Collection._label

*attribute* · *instance attribute*

```python
_label = label
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L297-L297)

### particula.citations._collection.Collection._report

*attribute* · *instance attribute*

```python
_report: _runs.Report | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L300-L300)

### particula.citations._collection.Collection.__init__

*method*

```python
def __init__(label: str | None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L296-L300)

### particula.citations._collection.Collection.cite

*method*

```python
def cite() -> _runs.Report
```

Resolve accepted calls and explicitly linked inputs once.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L302-L337)

## particula.citations._collection._Attempt

*class*

```python
class _Attempt(_Boundary)
```

Bases: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L226-L247)

### particula.citations._collection._Attempt._entered

*attribute* · *instance attribute*

```python
_entered = False
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L164-L164)

### particula.citations._collection._Attempt._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L163-L163)

### particula.citations._collection._Attempt.__enter__

*method*

```python
def __enter__() -> Callable[[], None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L227-L229)

### particula.citations._collection._Attempt._accept

*method*

```python
def _accept() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L231-L235)

### particula.citations._collection._Attempt._commit

*method*

```python
def _commit(frame: _Frame) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L237-L247)

### particula.citations._collection._Attempt.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L173-L189)

### particula.citations._collection._Attempt.__init__

*method*

```python
def __init__()
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L162-L164)

### particula.citations._collection._Attempt._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L166-L171)

### particula.citations._collection._Attempt._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L191-L210)

## particula.citations._collection._Boundary

*class*

```python
class _Boundary
```

Validate exit before consuming any state needed by the opening owner.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L159-L213)

### particula.citations._collection._Boundary._entered

*attribute* · *instance attribute*

```python
_entered = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L164-L164)

### particula.citations._collection._Boundary._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L163-L163)

### particula.citations._collection._Boundary.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L173-L189)

### particula.citations._collection._Boundary.__init__

*method*

```python
def __init__()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L162-L164)

### particula.citations._collection._Boundary._commit

*method*

```python
def _commit(frame: _Frame) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L212-L213)

### particula.citations._collection._Boundary._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L166-L171)

### particula.citations._collection._Boundary._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L191-L210)

## particula.citations._collection._Collector

*class*

```python
class _Collector(_Boundary)
```

Bases: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L340-L355)

### particula.citations._collection._Collector._label

*attribute* · *instance attribute*

```python
_label = label
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L343-L343)

### particula.citations._collection._Collector._run

*attribute* · *instance attribute*

```python
_run: Collection
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L344-L344)

### particula.citations._collection._Collector._entered

*attribute* · *instance attribute*

```python
_entered = False
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L164-L164)

### particula.citations._collection._Collector._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L163-L163)

### particula.citations._collection._Collector.__enter__

*method*

```python
def __enter__() -> Collection
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L346-L350)

### particula.citations._collection._Collector.__init__

*method*

```python
def __init__(label: str | None)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L341-L344)

### particula.citations._collection._Collector._commit

*method*

```python
def _commit(frame: _Frame) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L352-L355)

### particula.citations._collection._Collector.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L173-L189)

### particula.citations._collection._Collector._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L166-L171)

### particula.citations._collection._Collector._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L191-L210)

## particula.citations._collection._Completion

*class* · *dataclass*

```python
class _Completion
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L286-L290)

### particula.citations._collection._Completion.gaps

*attribute* · *instance attribute*

```python
gaps: frozenset[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L290-L290)

### particula.citations._collection._Completion.sources

*attribute* · *instance attribute*

```python
sources: frozenset[_runs.Report]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L289-L289)

### particula.citations._collection._Completion.uses

*attribute* · *instance attribute*

```python
uses: frozenset[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L288-L288)

### particula.citations._collection._Completion.__init__

*method*

```python
def __init__(uses: frozenset[str], sources: frozenset[_runs.Report], gaps: frozenset[str]) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L0-L0)

## particula.citations._collection._DiscardedScopeError

*class*

```python
class _DiscardedScopeError(RuntimeError)
```

Bases: `RuntimeError`

The opening context consumed an out-of-order scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L104-L105)

## particula.citations._collection._Frame

*class* · *dataclass*

```python
class _Frame
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L42-L50)

### particula.citations._collection._Frame.accepted

*attribute* · *class attribute* · *instance attribute*

```python
accepted: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L47-L47)

### particula.citations._collection._Frame.gaps

*attribute* · *class attribute* · *instance attribute*

```python
gaps: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L50-L50)

### particula.citations._collection._Frame.key

*attribute* · *instance attribute*

```python
key: _Scope
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L45-L45)

### particula.citations._collection._Frame.masked

*attribute* · *class attribute* · *instance attribute*

```python
masked: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L46-L46)

### particula.citations._collection._Frame.owner

*attribute* · *instance attribute*

```python
owner: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L44-L44)

### particula.citations._collection._Frame.sources

*attribute* · *class attribute* · *instance attribute*

```python
sources: frozenset[_runs.Report] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L49-L49)

### particula.citations._collection._Frame.uses

*attribute* · *class attribute* · *instance attribute*

```python
uses: frozenset[str] = frozenset()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L48-L48)

### particula.citations._collection._Frame.__init__

*method*

```python
def __init__(owner: tuple, key: _Scope, masked: bool = False, accepted: bool = False, uses: frozenset[str] = frozenset(), sources: frozenset[_runs.Report] = frozenset(), gaps: frozenset[str] = frozenset()) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L0-L0)

## particula.citations._collection._Scope

*class* · *dataclass*

```python
class _Scope
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L33-L39)

### particula.citations._collection._Scope.boundary

*attribute* · *instance attribute*

```python
boundary: ReferenceType[_Boundary]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L38-L38)

### particula.citations._collection._Scope.closed

*attribute* · *class attribute* · *instance attribute*

```python
closed: bool = False
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L39-L39)

### particula.citations._collection._Scope.context_token

*attribute* · *instance attribute*

```python
context_token: Token[None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L37-L37)

### particula.citations._collection._Scope.owner

*attribute* · *instance attribute*

```python
owner: tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L35-L35)

### particula.citations._collection._Scope.parent

*attribute* · *instance attribute*

```python
parent: _Frame | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L36-L36)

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

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L216-L218)

### particula.citations._collection._Suppression._entered

*attribute* · *instance attribute*

```python
_entered = False
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L164-L164)

### particula.citations._collection._Suppression._key

*attribute* · *instance attribute*

```python
_key: _Scope | None = None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L163-L163)

### particula.citations._collection._Suppression.__enter__

*method*

```python
def __enter__() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L217-L218)

### particula.citations._collection._Suppression.__exit__

*method*

```python
def __exit__(exc_type, exc_value, traceback) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L173-L189)

### particula.citations._collection._Suppression.__init__

*method*

```python
def __init__()
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L162-L164)

### particula.citations._collection._Suppression._commit

*method*

```python
def _commit(frame: _Frame) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L212-L213)

### particula.citations._collection._Suppression._enter

*method*

```python
def _enter(masked: bool = False, optional: bool = False) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L166-L171)

### particula.citations._collection._Suppression._finish_discard

*method*

```python
def _finish_discard(key: _Scope, exc_type) -> None
```

Inherited from: `particula.citations._collection._Boundary`

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L191-L210)

## particula.citations._collection._bind

*function*

```python
def _bind(frame: _Frame | None) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L81-L95)

## particula.citations._collection._check_exit_owner

*function*

```python
def _check_exit_owner(key: _Scope) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L108-L118)

## particula.citations._collection._close

*function*

```python
def _close(key: _Scope) -> _Frame
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L121-L131)

## particula.citations._collection._current

*function*

```python
def _current() -> _Frame | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L76-L78)

## particula.citations._collection._live

*function*

```python
def _live(frame: _Frame | None) -> _Frame | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L58-L64)

## particula.citations._collection._noop

*function*

```python
def _noop() -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L282-L283)

## particula.citations._collection._open

*function*

```python
def _open(boundary: _Boundary, *, masked: bool = False) -> _Scope
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L98-L101)

## particula.citations._collection._owner

*function*

```python
def _owner() -> tuple
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L20-L25)

## particula.citations._collection._top

*function*

```python
def _top() -> _Frame | None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L67-L73)

## particula.citations._collection.attempt

*function*

```python
def attempt() -> _Attempt
```

Stage candidate uses. Call the yielded accept function on selection.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L250-L252)

## particula.citations._collection.collect

*function*

```python
def collect(label: str | None = None) -> _Collector
```

Collect successful enrolled calls in an independent task-local scope.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L358-L360)

## particula.citations._collection.inherit

*function*

```python
def inherit(source: _runs.Report) -> None
```

Link the frozen reports of inputs that contributed to this result.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L148-L156)

## particula.citations._collection.mark

*function*

```python
def mark(scope: str) -> None
```

Record an enrolled result at its successful selection point.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L134-L138)

## particula.citations._collection.note_gap

*function*

```python
def note_gap(message: str) -> None
```

Stage a coverage limit alongside accepted uses without adding credit.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L141-L145)

## particula.citations._collection.successful

*function*

```python
def successful(scope: str)
```

Enroll a synchronous query for which every normal return contributes.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L255-L279)

## particula.citations._collection.suppress

*function*

```python
def suppress() -> _Suppression
```

Mask helpers during validation or execution by an unaudited owner.

[View source](https://github.com/uncscode/particula/blob/main/particula/citations/_collection.py#L221-L223)
