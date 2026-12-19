# particula.remote._colab_bootstrap

*module*

Send standard-library setup before installing Particula.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L1-L1)

## particula.remote._colab_bootstrap.WHEEL_CHUNK_BYTES

*attribute* · *module attribute*

```python
WHEEL_CHUNK_BYTES = 8 * 1024 ** 2
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L56-L56)

## particula.remote._colab_bootstrap._PYTHON

*attribute* · *module attribute*

```python
_PYTHON = 'env/bin/python'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L111-L111)

## particula.remote._colab_bootstrap._VALIDATE_EXTRAS

*attribute* · *module attribute*

```python
_VALIDATE_EXTRAS = '\nimport matplotlib, re, warp\nfrom importlib.metadata import version\nfor package, minimum in (("matplotlib", (3, 8)), ("warp-lang", (1, 11))):\n    pin = version(package)\n    if not re.fullmatch(r"[0-9]+\\.[0-9]+(?:\\.[0-9]+)*(?:\\.post[0-9]+)?", pin):\n        raise ValueError("Expected stable optional dependency")\n    if tuple(map(int, pin.split(".")[:2])) < minimum:\n        raise ValueError("Unsupported optional dependency")\n'
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L253-L262)

## particula.remote._colab_bootstrap._assemble

*function*

```python
def _assemble(filename: str, size: int) -> None
```

Reassemble an approved wheel in the fresh attempt directory.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L59-L72)

## particula.remote._colab_bootstrap._environment_digest

*function*

```python
def _environment_digest(env: Path) -> str
```

Pin the installed files and links before any simulation code runs.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L146-L174)

## particula.remote._colab_bootstrap._pip

*function*

```python
def _pip() -> list[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L114-L119)

## particula.remote._colab_bootstrap._run

*function*

```python
def _run(command: list[str], deadline: float) -> None
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L91-L108)

## particula.remote._colab_bootstrap._wheels

*function*

```python
def _wheels(request: dict) -> list[str]
```

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L75-L88)

## particula.remote._colab_bootstrap.create

*function*

```python
def create(base: Path, expected: str, deadline: float) -> None
```

Check the isolated interpreter and installer before uploading files.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L122-L143)

## particula.remote._colab_bootstrap.install

*function*

```python
def install(base: Path, expected: str, deadline: float) -> None
```

Report only a request-bound setup stage, never subprocess diagnostics.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L194-L249)

## particula.remote._colab_bootstrap.probe

*function*

```python
def probe(device: str, folder: Path) -> dict
```

Inspect the actual VM before sending any study data.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L16-L51)

## particula.remote._colab_bootstrap.reuse

*function*

```python
def reuse(base: Path, expected: str, parent: Path, pin: str) -> None
```

Create only a new workspace after verifying the original environment.

[View source](https://github.com/uncscode/particula/blob/main/particula/remote/_colab_bootstrap.py#L177-L191)
