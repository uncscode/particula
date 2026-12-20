# particula.recipes._citations

*module*

Local, opt-in citation evidence for an accepted recipe execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L1-L1)

## particula.recipes._citations._claim_handles

*attribute* · *module attribute*

```python
_claim_handles: set[socket.socket | FileIO] = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L26-L26)

## particula.recipes._citations._fork_lock

*attribute* · *module attribute*

```python
_fork_lock = Lock()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L25-L25)

## particula.recipes._citations.RecipeEvidence

*class*

```python
class RecipeEvidence
```

Stage uses locally until all steps, checks and writes succeed.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L122-L147)

### particula.recipes._citations.RecipeEvidence.gaps

*attribute* · *instance attribute*

```python
gaps = {Incomplete method coverage for {operation}}
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L127-L127)

### particula.recipes._citations.RecipeEvidence.uses

*attribute* · *instance attribute*

```python
uses: set[str] = set()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L126-L126)

### particula.recipes._citations.RecipeEvidence.__init__

*method*

```python
def __init__(operation: str)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L125-L127)

### particula.recipes._citations.RecipeEvidence.wrap

*method*

```python
def wrap(runnable)
```

Apply the native CPU owner's dispatch checks at actual execution.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L129-L147)

## particula.recipes._citations._after_fork_child

*function*

```python
def _after_fork_child()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L29-L37)

## particula.recipes._citations._check_saved_bytes

*function*

```python
def _check_saved_bytes(output: Path, expected_digest: str) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L207-L214)

## particula.recipes._citations._claim_handle

*function*

```python
def _claim_handle(opener, *args, **kwargs)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L48-L58)

## particula.recipes._citations._reserve

*function*

```python
def _reserve(destination: Path)
```

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L71-L119)

## particula.recipes._citations.publish

*function*

```python
def publish(evidence, path: Path, output: Path, source)
```

Bind to one opened result, then atomically replace only the companion.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L150-L204)

## particula.recipes._citations.reserve_outputs

*function*

```python
def reserve_outputs(output, companion)
```

Claim both names through analysis save, verification and rollback.

[View source](https://github.com/uncscode/particula/blob/main/particula/recipes/_citations.py#L61-L68)
