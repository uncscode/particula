# particula.remote._colab_worker

*module*

One installed foreground supervisor on a private Linux Colab runtime.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L1-L1)

## particula.remote._colab_worker.WORKER

*attribute* · *module attribute*

```python
WORKER = 'particula.remote._colab_worker'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L149-L149)

## particula.remote._colab_worker.folder

*attribute* · *module attribute*

```python
folder = Path(sys.argv[1])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L165-L165)

## particula.remote._colab_worker.staged

*attribute* · *module attribute*

```python
staged = _resolve(work.parent, sys.argv[2])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L154-L154)

## particula.remote._colab_worker.work

*attribute* · *module attribute*

```python
work = Path.cwd()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L153-L153)

## particula.remote._colab_worker._execute

*function*

```python
def _execute(attempt: Path, expected: str, limit: float) -> tuple[int, bool, str | None]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L101-L146)

## particula.remote._colab_worker._resolve

*function*

```python
def _resolve(attempt: Path, expected: str) -> dict
```

Reconstruct the job from the transferred bytes and installed pins.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L17-L40)

## particula.remote._colab_worker._run_resolved

*function*

```python
def _run_resolved(attempt: Path, expected: str, deadline: float, run: dict) -> int
```

Start a verified attempt once and publish its completion.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L57-L98)

## particula.remote._colab_worker._supervise

*function*

```python
def _supervise(attempt: Path, expected: str, deadline: float) -> int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L52-L54)

## particula.remote._colab_worker._tail

*function*

```python
def _tail(stream: BinaryIO) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L43-L49)
