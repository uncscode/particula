# particula.remote._colab_worker

*module*

One installed foreground supervisor on a private Linux Colab runtime.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L1-L1)

## particula.remote._colab_worker.WORKER

*attribute* · *module attribute*

```python
WORKER = 'particula.remote._colab_worker'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L109-L109)

## particula.remote._colab_worker.folder

*attribute* · *module attribute*

```python
folder = Path(sys.argv[1])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L124-L124)

## particula.remote._colab_worker.staged

*attribute* · *module attribute*

```python
staged = _resolve(work.parent, sys.argv[2])
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L114-L114)

## particula.remote._colab_worker.work

*attribute* · *module attribute*

```python
work = Path.cwd()
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L113-L113)

## particula.remote._colab_worker._resolve

*function*

```python
def _resolve(attempt: Path, expected: str) -> dict
```

Reconstruct the job from the transferred bytes and installed pins.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L17-L34)

## particula.remote._colab_worker._supervise

*function*

```python
def _supervise(attempt: Path, expected: str, deadline: float) -> int
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L46-L106)

## particula.remote._colab_worker._tail

*function*

```python
def _tail(stream: BinaryIO) -> str
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_worker.py#L37-L43)
